#!/usr/bin/env python3
"""
FDFD wavepacket: a Gaussian (or uniform) sweep of wavelengths through an
optical Schwarzschild / Kerr-Newman black hole, solved with the repository's
FDFD solver and drawn as ONE superposed image.

Companion of  Wavepacket/code/wave_packet_2D.py  (same packet
definition, same Cauchy dispersion, same sign conventions), but every
wavelength is a full-wave FDFD solve instead of a ray.

    n(P, lambda) = n_base(P) * n_cauchy(lambda),   n_cauchy = A + B / lambda^2
                   (lambda in NANOMETRES, B in nm^2  -- exactly as in the wavepacket code)

Colour convention of the plot
    every wavelength has its wavepacket colour c(lambda) (same HSV mapping as
    the wavepacket code) and contributes  weight(lambda) * |E_z(x,y)| * c(lambda)
    to the pixel -> the brightness of each colour is the local field strength.

Expected files in the same folder (from the repository):
    fdfd.py, Schwarzchild.py, Kerr_Newman.py, annuli.py, cases.py, geodesics.py

Examples
    python wavepacket_fdfd.py                               # settings below
    python wavepacket_fdfd.py --mode schwarzschild --b 3
    python wavepacket_fdfd.py --A 1.5 --B 3e4 --n 15 --res 6     # quick preview
    python wavepacket_fdfd.py --mode kerr_newman --b -5 --spin 0.5 --charge 0.3
"""

import argparse
import hashlib
import os
import sys
import time
import warnings

# Make shared modules importable no matter where the script is run from.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
for _d in ("General", "FDFD/code"):
    _p = os.path.join(_REPO_ROOT, *_d.split('/'))
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.interpolate import RegularGridInterpolator

# ---- repository modules -----------------------------------------------------
from fdfd import FDFD2D
from annuli import annulus_edges_with_half_ends
from Schwarzchild import schwarzschild_annuli_profile, refractive_index_schwarzschild
from Kerr_Newman import (kerr_newman_annuli_profile, refractive_index_kn_continuous,
                         kerr_newman_radius)
from cases import kn_auto_P_min
from geodesics import schwarzschild_geodesic_xy, kerr_newman_geodesic_xy


# =============================================================================
# USER PARAMETERS  (also overridable from the command line, see --help)
# =============================================================================
MODE = "schwarzschild"        # "schwarzschild" or "kerr_newman"

# Black hole  (same conventions as wave_packet_2D.py)
B_INF = -5.0                # impact parameter b_inf (units of M). For Kerr-Newman the SIGN selects
                            # co-rotating (+) / counter-rotating (-). Beam sits at x = B_INF * M.
KN_SPIN = 0.5               # a_hat >= 0  (do NOT use a negative sign; use negative B_INF instead)
KN_CHARGE = 0.3             # rho_Q

# Dispersion:  n_cauchy = A + B / lambda^2   (lambda in nm, B in nm^2)
CAUCHY_A = 1.5              # same value as wave_packet_2D.py
CAUCHY_B = 5000              # same value as wave_packet_2D.py  (nm^2)

# Wavepacket (same definition as wave_packet_2D.py)
USE_GAUSSIAN_PACKET = True  # True: Gaussian weights, False: uniform weights in [LAMBDA_MIN, LAMBDA_MAX]
LAMBDA_CENTER = 550.0       # nm  (Gaussian mode)
LAMBDA_SIGMA = 100.0        # nm  (Gaussian mode)
LAMBDA_RANGE_SIGMA = 3.0    # wavelengths span centre +- this many sigma
LAMBDA_MIN = 380.0          # nm  (uniform mode)
LAMBDA_MAX = 750.0          # nm  (uniform mode)
N_WAVELENGTHS = 30          # <<< HOW MANY wavelengths are sampled (evenly) inside the packet interval
                            #     [LAMBDA_CENTER -/+ LAMBDA_RANGE_SIGMA*LAMBDA_SIGMA]  (or [LAMBDA_MIN, LAMBDA_MAX]
                            #     in uniform mode). One FDFD solve each -> cost is linear in this number.
                            #     Command line:  --n 15
WEIGHT_CUTOFF = 0.0         # skip wavelengths whose weight is below this (e.g. 0.02 skips the far tails)

# Geometry / discretisation (same as the FDFD repo: M = 2.5 um, P0 = 6, domain = 2*P0*M = 30 um)
M_UM = 2.5                  # um. Smaller M = smaller domain = much cheaper (but rougher optics)
P0 = 6.0                    # outer radius of the optical BH in units of M
N_ANNULI_SCH = 16           # annuli, Schwarzschild (repo value)
N_ANNULI_KN = 21            # annuli, Kerr-Newman (repo value)
N_PML = 12
RESOLUTION = 8              # grid points per wavelength *in the background medium* (lambda / n_cauchy)
MAX_CELLS_PER_SIDE = 800    # memory guard. 800 -> <= ~0.7 M unknowns per solve. Short wavelengths hit
                            # this cap first (they get coarser than RESOLUTION and a note is printed).
                            # Raise it (1000-1400) if you have >=16 GB RAM or pypardiso installed.

# Plot / colour scale  (all overridable from the command line)
DISPLAY_PIXELS = 1100
WEIGHT_POWER = 0.5          # colour weight of each wavelength = packet_weight ** WEIGHT_POWER.
                            #   1.0 = true Gaussian weights (tails almost invisible),
                            #   0.5 = lifts the red/violet tails so ALL colours show, 0 = flat spectrum
WHITE_BALANCE = True        # divide each colour channel by its total spectral weight, so equal field strength
                            # at every wavelength shows as neutral white and only real differences show as colour
SATURATION = 1.5            # colour vividness (1 = unchanged)
GAMMA = 0.55                # <1 brightens weak fields (brightness itself still follows the field strength)
EXPOSURE_PERCENTILE = 99.9  # brightest 0.1 % of pixels reach full brightness (auto exposure)
EXPOSURE = None             # None = automatic; a number = fixed brightness divisor
SHOW_ANNULI = True
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "wavepacket_fdfd")


# =============================================================================
# Dispersion, packet, colours   (helpers copied from wave_packet_2D.py)
# =============================================================================
def n_cauchy(wavelength_nm, A, B):
    """Cauchy dispersion, wavelength in nm, B in nm^2 (as in the wavepacket code)."""
    return A + B / np.asarray(wavelength_nm, dtype=float) ** 2


def gaussian_intensity(wavelength, center, sigma):
    return np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)


def wavelength_to_rgb(wavelength):
    wl = np.clip(wavelength, 380, 750)
    hue = 0.75 - (wl - 380) / (750 - 380) * 0.75
    return hsv_to_rgb([hue, 1.0, 1.0])


def packet(cfg):
    if cfg["gaussian"]:
        lo = cfg["center"] - cfg["range_sigma"] * cfg["sigma"]
        hi = cfg["center"] + cfg["range_sigma"] * cfg["sigma"]
        wl = np.linspace(lo, hi, cfg["n_wl"])
        w = gaussian_intensity(wl, cfg["center"], cfg["sigma"])
    else:
        wl = np.linspace(cfg["lmin"], cfg["lmax"], cfg["n_wl"])
        w = np.ones_like(wl)
    return wl, w


# =============================================================================
# Black-hole profile (annuli) for either mode
# =============================================================================
def build_profile(cfg):
    """
    Returns dict: edges (dimensionless, outer->inner), n_base per annulus,
    P_min, and helper info. n_base is the wavepacket's n_geo (normalised n(P0)=1).
    """
    mode, b = cfg["mode"], cfg["b"]
    if mode == "schwarzschild":
        P_min, n_ann = 2.0, N_ANNULI_SCH
        edges = annulus_edges_with_half_ends(P_min, P0, n_ann)
        _, n_base = schwarzschild_annuli_profile(abs(b), P_min, P_max=P0,
                                                 n_annuli=n_ann, n_at_P0=1.0, P0=P0)
        ell = None
        r_h = 2.0
    else:
        a, Q = cfg["spin"], cfg["charge"]
        if a < 0:
            warnings.warn("KN_SPIN should be >= 0; use a negative B_INF for counter-rotation.")
        ell = 1 if b >= 0 else -1                     # = sign(B_INF), as in wave_packet_2D.py
        r_h = kerr_newman_radius(a, Q)                # raises if naked singularity
        P_min, n_ann = kn_auto_P_min(a, Q, b), N_ANNULI_KN
        edges = annulus_edges_with_half_ends(P_min, P0, n_ann)
        _, n_base = kerr_newman_annuli_profile(a, Q, b, P_min, P_max=P0, n_annuli=n_ann,
                                               ell_sign=ell, n0=1.0, P0=P0)
    return dict(edges=np.asarray(edges), n_base=np.asarray(n_base, float),
                P_min=P_min, ell=ell, r_h=r_h)


def n_base_continuous(r, cfg):
    """Continuous n_geo(r) (for the dispersion plot)."""
    if cfg["mode"] == "schwarzschild":
        return refractive_index_schwarzschild(P=r, b_inf=abs(cfg["b"]), n_at_P0=1.0, P0=P0)
    ell = 1 if cfg["b"] >= 0 else -1
    return refractive_index_kn_continuous(P=r, a=cfg["spin"], rho_Q=cfg["charge"],
                                          b_inf=cfg["b"], ell_sign=ell, P0=P0, n0=1.0)


# =============================================================================
# One FDFD solve at one wavelength
# =============================================================================
def solve_wavelength(wl_nm, prof, cfg):
    lam = wl_nm * 1e-3                                   # um
    nc = float(n_cauchy(wl_nm, cfg["A"], cfg["B"]))
    L = 2.0 * P0 * cfg["M"]
    dx = lam / (cfg["res"] * nc)
    capped = False
    if L / dx > cfg["max_cells"]:
        dx, capped = L / cfg["max_cells"], True

    n_values = prof["n_base"] * nc                       # <-- n = n_base * (A + B/lambda^2)
    fdfd = FDFD2D(L, L, dx, lam, N_PML)
    fdfd.set_annular_permittivity(0.0, 0.0, prof["edges"] * cfg["M"], n_values,
                                  inner_eps=n_values[-1] ** 2 - 1j * np.pi)
    fdfd.set_gaussian_beam_source(cfg["b"] * cfg["M"], lam / 2.0, P0 * cfg["M"])

    n_side = fdfd.Nx_phys
    ppw = lam / (dx * nc)                                # points per wavelength in the background medium
    print(f"lambda={wl_nm:6.1f} nm  n_c={nc:.3f}  grid={fdfd.Nx}x{fdfd.Ny} "
          f"({fdfd.N/1e6:.2f} M unknowns)  {ppw:.1f} pts/wl"
          f"{'  [capped by MAX_CELLS_PER_SIDE]' if capped else ''} ... ", end="", flush=True)
    t0 = time.time()
    fdfd.solve()
    print(f"{time.time() - t0:5.1f} s")

    sl = slice(N_PML, N_PML + n_side)
    amp = np.abs(fdfd.E_z[sl, sl]).astype(np.float32)
    amp /= amp.max()                                      # unit incident-beam amplitude for every lambda
    return dict(x=fdfd.x[sl], y=fdfd.y[sl], amp=amp)


def get_amplitude(wl_nm, prof, cfg, outdir, use_cache):
    key = repr((round(wl_nm, 6), cfg["mode"], cfg["b"], cfg["spin"], cfg["charge"], cfg["A"],
                cfg["B"], cfg["res"], cfg["max_cells"], cfg["M"], P0, N_PML,
                N_ANNULI_SCH, N_ANNULI_KN))
    path = os.path.join(outdir, "cache", f"E_{wl_nm:.2f}nm_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz")
    if use_cache and os.path.exists(path):
        d = np.load(path)
        print(f"lambda={wl_nm:6.1f} nm  (cached)")
        return dict(x=d["x"], y=d["y"], amp=d["amp"])
    sim = solve_wavelength(wl_nm, prof, cfg)
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **sim)
    return sim


# =============================================================================
# Reference geodesic (n_cauchy = 1), converted to the FDFD-repo convention
# =============================================================================
def reference_geodesic(cfg, prof):
    b_f, sgn = abs(cfg["b"]), (1 if cfg["b"] >= 0 else -1)
    try:
        if cfg["mode"] == "schwarzschild":
            _, _, rho, phi = schwarzschild_geodesic_xy(b_f, P0, P_end=2.01)
        else:
            # (a, b<0, ell=-1) is identical to (-a, |b|, +1) -> the repo's own KN convention
            _, _, rho, phi = kerr_newman_geodesic_xy(cfg["spin"] * sgn, cfg["charge"], b_f, +1,
                                                     P0, prof["P_min"] + 0.01)
    except Exception as exc:                              # geodesic is only decoration
        warnings.warn(f"geodesic skipped: {exc}")
        return None
    if len(rho) < 2 or b_f >= P0:
        return None
    phi_off = np.arctan2(-np.sqrt(P0 ** 2 - b_f ** 2), b_f)
    M = cfg["M"]
    X = sgn * rho * np.cos(phi + phi_off) * M            # sgn: mirror to the beam side x = b*M
    Y = rho * np.sin(phi + phi_off) * M
    X = np.concatenate([[X[0], X[0]], X])
    Y = np.concatenate([[-P0 * M * 1.05, Y[0]], Y])
    return X, Y


# =============================================================================
# Compositing and plotting
# =============================================================================
def resample(sim, L, npix):
    xs = np.linspace(-L / 2 * 0.9999, L / 2 * 0.9999, npix)
    XX, YY = np.meshgrid(xs, xs, indexing="ij")
    f = RegularGridInterpolator((sim["x"], sim["y"]), sim["amp"], bounds_error=False, fill_value=0.0)
    return f(np.stack([XX.ravel(), YY.ravel()], axis=-1)).reshape(npix, npix).T   # (ny, nx)


def circle(ax, R, **kw):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R * np.cos(t), R * np.sin(t), **kw)


def plot_composite(rgb, wl, w, cfg, prof, geo, outdir):
    M = cfg["M"]
    L = 2 * P0 * M
    fig, ax = plt.subplots(figsize=(9.5, 9.5), facecolor="black")
    ax.imshow(rgb, origin="lower", extent=(-L / 2, L / 2, -L / 2, L / 2), interpolation="bilinear")

    if SHOW_ANNULI:
        for e in prof["edges"][1:-1]:
            circle(ax, e * M, color="#cccccc", lw=0.3, alpha=0.25)
    circle(ax, P0 * M, color="white", lw=1.4, alpha=0.9)
    circle(ax, 2 * M, color="#66ccff", lw=1.4)
    ax.text(2 * M * np.cos(np.deg2rad(60)), 2 * M * np.sin(np.deg2rad(60)), r"$R_S$", color="#66ccff",
            fontsize=11, fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="black", edgecolor="none", alpha=0.55, pad=1.5))
    if cfg["mode"] == "kerr_newman":
        if abs(prof["r_h"] - 2.0) > 1e-3:
            circle(ax, prof["r_h"] * M, color="#ff6699", lw=1.3, ls="--")
        if abs(prof["P_min"] - prof["r_h"]) > 0.05:
            circle(ax, prof["P_min"] * M, color="#aaaaaa", lw=1.0, ls=":")
    if geo is not None:
        ax.plot(*geo, color="white", lw=1.1, ls="--", alpha=0.9)

    ax.set_xlim(-L / 2, L / 2); ax.set_ylim(-L / 2, L / 2); ax.set_aspect("equal")
    ax.set_facecolor("black"); ax.tick_params(colors="white")
    ax.set_xlabel("μm", color="white"); ax.set_ylabel("μm", color="white")
    for s in ax.spines.values():
        s.set_color("white")

    name = cfg["mode"].replace("_", "-").title()
    if cfg["mode"] == "kerr_newman":
        rot = "counter-rotating" if cfg["b"] < 0 else "co-rotating"
        head = rf"{name} FDFD wavepacket  ($\hat a$={cfg['spin']}, $\rho_Q$={cfg['charge']}, {rot})"
    else:
        head = f"{name} FDFD wavepacket"
    pk = (rf"Gaussian packet  $\lambda_0$={cfg['center']:.0f} nm, $\sigma$={cfg['sigma']:.0f} nm"
          if cfg["gaussian"] else f"uniform {cfg['lmin']:.0f}–{cfg['lmax']:.0f} nm")
    ax.set_title(f"{head}\n{pk}, {len(wl)} wavelengths,  $\\hat b_\\infty$={cfg['b']:g}\n"
                 rf"$n=n_{{base}}\,(A+B/\lambda^2)$, A={cfg['A']:g}, B={cfg['B']:g} nm²",
                 color="white", fontsize=11)

    # spectrum strip: colour = wavelength, brightness = packet weight
    ins = ax.inset_axes([0.25, -0.115, 0.5, 0.025])   # below the map
    strip = np.array([wavelength_to_rgb(l) * wi for l, wi in zip(wl, w)])[None]
    ins.imshow(strip, aspect="auto", extent=(wl[0], wl[-1], 0, 1))
    ins.set_yticks([]); ins.tick_params(colors="white", labelsize=7)
    ins.set_xlabel("wavelength (nm)", color="white", fontsize=7, labelpad=1)
    for s in ins.spines.values():
        s.set_color("white")

    out = os.path.join(outdir, f"FDFD_wavepacket_{cfg['mode']}_b{cfg['b']:g}.png")
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"Saved {out}")
    return fig


def plot_dispersion(wl, w, cfg, prof, outdir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="black")
    lam = np.linspace(wl[0], wl[-1], 200)
    for r in [r for r in (3.0, 4.0, 5.0, 6.0) if r > prof["P_min"]]:
        nb = float(np.asarray(n_base_continuous(np.array([r]), cfg)).ravel()[0])
        a1.plot(lam, nb * n_cauchy(lam, cfg["A"], cfg["B"]), lw=2, label=f"r = {r:.1f} M")
    a1.set_xlabel("Wavelength (nm)"); a1.set_ylabel(r"$n(\lambda)$"); a1.set_title("Dispersion profile")
    a1.legend(facecolor="black", edgecolor="white", labelcolor="white")
    a2.plot(lam, n_cauchy(lam, cfg["A"], cfg["B"]), color="#66ccff", lw=2, label=r"$n_{Cauchy}(\lambda)$")
    a2.set_ylabel(r"$n_{Cauchy}$", color="#66ccff"); a2.set_xlabel("Wavelength (nm)")
    a3 = a2.twinx()
    a3.plot(wl, w, "o-", color="#ffcc33", ms=3, label="packet weight")
    a3.set_ylabel("packet weight", color="#ffcc33")
    a2.set_title("Cauchy term and spectral weights")
    for a in (a1, a2, a3):
        a.set_facecolor("black"); a.tick_params(colors="white")
        a.xaxis.label.set_color("white"); a.title.set_color("white")
        for s in a.spines.values():
            s.set_color("white")
    a1.yaxis.label.set_color("white")
    a1.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(outdir, f"FDFD_wavepacket_{cfg['mode']}_dispersion.png")
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved {out}")
    return fig


# =============================================================================
# Main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["schwarzschild", "kerr_newman"], default=MODE)
    p.add_argument("--b", type=float, default=B_INF, help="impact parameter (sign = rotation sense for KN)")
    p.add_argument("--spin", type=float, default=KN_SPIN)
    p.add_argument("--charge", type=float, default=KN_CHARGE)
    p.add_argument("--A", type=float, default=CAUCHY_A, help="Cauchy A")
    p.add_argument("--B", type=float, default=CAUCHY_B, help="Cauchy B in nm^2")
    p.add_argument("--center", type=float, default=LAMBDA_CENTER)
    p.add_argument("--sigma", type=float, default=LAMBDA_SIGMA)
    p.add_argument("--range-sigma", type=float, default=LAMBDA_RANGE_SIGMA)
    p.add_argument("--uniform", action="store_true", default=not USE_GAUSSIAN_PACKET,
                   help="uniform weights over [--lmin, --lmax] instead of a Gaussian packet")
    p.add_argument("--lmin", type=float, default=LAMBDA_MIN)
    p.add_argument("--lmax", type=float, default=LAMBDA_MAX)
    p.add_argument("--n", "--n-wavelengths", dest="n", type=int, default=N_WAVELENGTHS,
                   help="how many wavelengths to sample inside the packet interval (one FDFD solve each)")
    p.add_argument("--min-weight", type=float, default=WEIGHT_CUTOFF)
    p.add_argument("--M", type=float, default=M_UM, help="M in um (sets the domain size 2*P0*M)")
    p.add_argument("--res", type=int, default=RESOLUTION)
    p.add_argument("--max-cells", type=int, default=MAX_CELLS_PER_SIDE)
    p.add_argument("--exposure-percentile", type=float, default=EXPOSURE_PERCENTILE,
                   help="pixel-brightness percentile mapped to full brightness (raise it to avoid white saturation)")
    p.add_argument("--gamma", type=float, default=GAMMA, help="<1 brightens weak fields")
    p.add_argument("--weight-power", type=float, default=WEIGHT_POWER,
                   help="colour weight = packet_weight**p ; smaller p makes the spectral tails more visible")
    p.add_argument("--saturation", type=float, default=SATURATION, help="colour vividness")
    p.add_argument("--no-white-balance", action="store_true", default=not WHITE_BALANCE)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-geodesic", action="store_true")
    p.add_argument("--show", action="store_true")
    return p.parse_args()


def tone_map(raw, wl, w_disp, args):
    """
    raw: summed  weight * |E| * colour   (H, W, 3).
    1) white balance: divide each channel by its total spectral weight -> a pixel where every wavelength has
       the same field strength is neutral; colour appears only where the spectrum is unbalanced.
    2) hue-preserving brightness: brightness follows the total field strength (auto exposure + gamma),
       the hue is kept, so bright regions do not wash out to white.
    3) saturation boost.
    """
    img = raw.copy()
    if not args.no_white_balance:
        S = np.sum([wi * wavelength_to_rgb(l) for l, wi in zip(wl, w_disp)], axis=0)
        img /= np.maximum(S, 1e-12)[None, None, :]
    v = img.max(axis=2)                                        # brightness ~ field strength
    scale = EXPOSURE if EXPOSURE is not None else np.percentile(v, args.exposure_percentile)
    v_out = np.clip(v / max(scale, 1e-12), 0, 1) ** args.gamma
    hue = img / np.maximum(v, 1e-12)[..., None]                # per-pixel colour, max channel = 1
    rgb = hue * v_out[..., None]
    if args.saturation != 1.0:
        hsv = rgb_to_hsv(np.clip(rgb, 0, 1))
        hsv[..., 1] = np.clip(hsv[..., 1] * args.saturation, 0, 1)
        rgb = hsv_to_rgb(hsv)
    return np.clip(rgb, 0, 1)


def main():
    args = parse_args()
    cfg = dict(mode=args.mode, b=args.b, spin=args.spin, charge=args.charge, A=args.A, B=args.B,
               gaussian=not args.uniform, center=args.center, sigma=args.sigma,
               range_sigma=args.range_sigma, lmin=args.lmin, lmax=args.lmax, n_wl=args.n,
               M=args.M, res=args.res, max_cells=args.max_cells)
    os.makedirs(args.outdir, exist_ok=True)

    L = 2 * P0 * cfg["M"]
    if abs(cfg["b"]) * cfg["M"] + 2.5 > L / 2:
        warnings.warn("|b_inf|*M is close to the domain edge: the beam channel may be clipped.")

    prof = build_profile(cfg)
    wl, w = packet(cfg)
    keep = w >= args.min_weight
    wl, w = wl[keep], w[keep]

    print(f"Mode: {cfg['mode']} | b_inf = {cfg['b']:g}" +
          (f" | a = {cfg['spin']}, rho_Q = {cfg['charge']}, ell_sign = {prof['ell']:+d}"
           if cfg["mode"] == "kerr_newman" else ""))
    print(f"n_cauchy = {cfg['A']:g} + {cfg['B']:g}/lambda^2  (lambda in nm) | "
          f"P_min = {prof['P_min']:.3f} | domain = {L:g} um | {len(wl)} wavelengths "
          f"({wl[0]:.0f}-{wl[-1]:.0f} nm)\n")

    # ---- solve each wavelength and accumulate the coloured superposition ----
    w_disp = w ** args.weight_power                       # colour weight (tails lifted for visibility)
    raw = np.zeros((DISPLAY_PIXELS, DISPLAY_PIXELS, 3))
    t_all = time.time()
    for i, (lam_nm, wi) in enumerate(zip(wl, w_disp), 1):
        print(f"[{i:2d}/{len(wl)}] ", end="")
        sim = get_amplitude(lam_nm, prof, cfg, args.outdir, use_cache=not args.no_cache)
        raw += (wi * resample(sim, L, DISPLAY_PIXELS))[..., None] * wavelength_to_rgb(lam_nm)[None, None, :]
        del sim
    print(f"\nAll solves done in {time.time() - t_all:.0f} s")

    rgb = tone_map(raw, wl, w_disp, args)

    geo = None if args.no_geodesic else reference_geodesic(cfg, prof)
    figs = [plot_composite(rgb, wl, w_disp, cfg, prof, geo, args.outdir),
            plot_dispersion(wl, w, cfg, prof, args.outdir)]
    if args.show:
        plt.show()
    for f in figs:
        plt.close(f)


if __name__ == "__main__":
    main()
