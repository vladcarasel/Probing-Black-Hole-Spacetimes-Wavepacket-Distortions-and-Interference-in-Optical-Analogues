#!/usr/bin/env python3
"""
Like-for-like comparison of the GR and the optical wavepacket programs.

Fixing b/R_S only fixes the *trajectory*. Three different things decide how much a packet is deformed, and this
script separates them:

  1. SIZE RATIO  eps = sigma/R_S.  A packet much smaller than the hole hardly deforms in GR. A real black hole has
     eps << 1, but an optical one (R_S = 5 um) can never go below the Fourier limit of the light (eps ~ 0.05 for
     a 100 nm wide spectrum) or the diffraction limit of its width -> compare GR and optical only at the SAME eps.
  2. ANALOGUE vs GEODESIC.  The repository index n(r; b_inf) reproduces the geodesic only for its design impact
     parameter; neighbouring rays deviate, with ~2.4x the differential deflection of the true geodesics.
     -> part 0 (swept angle vs b) and the "optical, B = 0" column of part 1 (same rays, no dispersion).
  3. MATERIAL DISPERSION (Cauchy A, B). A red-to-blue delay proportional to (path length) x B x (bandwidth),
     absent in GR. It is the same in units of M for every hole size, so in units of R_S it does not shrink by itself;
     part 2 gives the smallest packet that survives the passage as a function of the hole size.

Physics: exactly that of the 3-D programs (gr_wavepacket_3d.py, optical_wavepacket_3d.py), so the numbers
match their figures.  Optical: a device of radius EDGE_OVER_RS (vacuum outside, packet created at the start radius,
dispersion from the flat entrance face).  GR: spectrum measured at the start point (EMIT_AT_START).  Both settings
default to the values in the 3-D programs.  Every run is integrated until the central ray is back at the start radius (the
passage), i.e. without the far-field extension of the 3-D figures.

Needs gr_wavepacket_3d.py, optical_wavepacket_3d.py, wave_packet_2D.py (and the repository modules).
    python compare_gr_optical.py                    # a few minutes
    python compare_gr_optical.py --bh-size 5 --diffraction --n 4000
    python compare_gr_optical.py --edge-over-rs none --no-emit-at-start    # the old, unbounded medium
"""

import argparse
import contextlib
import io
import os

import numpy as np
import matplotlib.pyplot as plt

import gr_wavepacket_3d as g
import optical_wavepacket_3d as o
from optical_wavepacket_3d import fmt_len
from wave_packet_2D import OpticalBlackHoleDispersive

# =============================================================================
# PARAMETERS  (all can also be overridden from the command line, see --help)
# =============================================================================
# Dispersion of the optical medium:  n = n_base(r) * (A + B / lambda^2),  lambda in nm, B in nm^2
CAUCHY_A = 1.5             # same value as wave_packet_2D.py
CAUCHY_B = 5000             # same value as wave_packet_2D.py  [nm^2]

BH_SIZE_UM = 2.5           # M of the (optical) black hole [um]
B_OVER_RS = 8.0            # impact parameter / R_S
START_OVER_RS = 25       # start radius / R_S
LAMBDA0_NM = 550.0         # central wavelength [nm]
LAMBDA_SIGMA_NM = 100.0    # spectral rms width [nm]
PACKET_LENGTH_UM = 3.75    # reference packet (scale 1) rms length [um]
PACKET_WIDTH_UM = 1.5      # reference packet (scale 1) rms width [um]
PACKET_SCALES = [1.0, 0.5, 0.25, 0.1, 0.05]
N_PHOTONS = 3000
SEED = 7
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "compare_gr_optical")
# ---- MODEL: the same as the 3-D programs (their settings are the defaults) ----
EDGE_OVER_RS = o.EDGE_OVER_RS     # radius of the optical device / R_S, vacuum outside (None: old unbounded medium)
EMIT_AT_START = g.EMIT_AT_START   # GR: spectrum measured at the start point (False: at infinity)
# ---- FIGURE (white, drawn at its printed size, saved as PNG and PDF + caption text) ----
PAPER_FIG_WIDTH_IN = 7.0   # full text width [in]: 7.0 for two-column journals, ~6.3 for A4 one-column
PAPER_FIG_HEIGHT_IN = 2.6  # [in]
PAPER_FONT_PT = 9.0        # text size at the printed size [pt]


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def metrics(res, st, frac_key):
    """rms size (units of M) along / across the motion, initially and at the end, + absorbed fraction."""
    pc = res["pos"][:, 0, :].astype(float)

    def sizes(j):
        a = st["active"][j]
        P = res["pos"][j][a].astype(float) - pc[j]
        e_par, e_1, e_2 = g.packet_axes(pc[j], st["vdir"][j])
        return np.array([np.std(P @ e_par), np.std(P @ e_1), np.std(P @ e_2)])

    s0, s1 = sizes(0), sizes(-1)
    return dict(par0=s0[0], par1=s1[0], perp0=s0[1:].mean(), perp1=s1[1:].mean(), absorbed=st[frac_key][-1],
                lag=float(st["chirp"][-1]) if "chirp" in st else np.nan)


def gr_config(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, diffraction, seed, emit=EMIT_AT_START, frames=61):
    cfg = dict(M_um=M, b_over_rs=b_rs, start_over_rs=start, packet_length_um=L_um, packet_width_um=W_um,
               diffraction=diffraction, n=n, lam0=lam0, lam_sigma=lam_sig, gain=1.0, frames=frames, dt=0.02, seed=seed)
    g.derive_geometry(cfg)
    cfg["r_ref"] = cfg["r_start"] if emit else None          # where the spectrum is measured (as in the 3-D programs)
    return cfg


def run_gr_passage(cfg):
    """The 3-D GR run, integrated until the central photon is back at the start radius (or captured)."""
    pk = g.make_packet(cfg, np.random.default_rng(cfg["seed"]))
    T, _, _, returned = g.central_track(pk, 0.02, 2000.0)
    cfg["t_max"] = float(T[-1] * (1.02 if returned else 1.0))
    res = _quiet(g.run, cfg)
    return res, _quiet(g.stats, res, cfg)


def opt_config(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, A, B, diffraction, seed, range_sigma=3.0,
               edge_over_rs=EDGE_OVER_RS, frames=61):
    cfg = dict(mode="schwarzschild", M_um=M, b_over_rs=b_rs, start_over_rs=start, packet_length_um=L_um,
               packet_width_um=W_um, diffraction=diffraction, spin=0.5, charge=0.3, A=A, B=B, group=True, lam0=lam0,
               lam_sigma=lam_sig, range_sigma=range_sigma, n_wl=30, gaussian=True, n=n, frames=frames, dt=0.06,
               seed=seed, edge_over_rs=edge_over_rs)
    o.derive_geometry(cfg)
    obh = o.Device(OpticalBlackHoleDispersive(mode="schwarzschild", b_inf=cfg["b"], r_start=cfg["r_start"],
                                              p0_norm=o.P0_NORM, kn_spin=0.5, kn_charge=0.3, cauchy_a=A, cauchy_b=B), cfg)
    return cfg, obh


def run_opt_passage(cfg, obh):
    """The 3-D optical run, integrated until the central ray is back at the start radius (or absorbed)."""
    x, v, lam, _, _ = o.make_packet(cfg, np.random.default_rng(cfg["seed"]), obh.launch_y(cfg["b"]))
    T, _, _, returned = o.central_track(obh, cfg, x, v, lam, cfg["dt"])
    cfg["t_max"] = float(T[-1] * (1.02 if returned else 1.0))
    res = _quiet(o.run, cfg, obh)
    return res, _quiet(o.stats, res, cfg, obh)


def run_gr(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, diffraction, seed, emit=EMIT_AT_START):
    res, st = run_gr_passage(gr_config(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, diffraction, seed, emit))
    return metrics(res, st, "frac_captured")


def run_opt(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, A, B, diffraction, seed, range_sigma=3.0,
            edge_over_rs=EDGE_OVER_RS):
    cfg, obh = opt_config(M, b_rs, start, L_um, W_um, n, lam0, lam_sig, A, B, diffraction, seed, range_sigma,
                          edge_over_rs)
    res, st = run_opt_passage(cfg, obh)
    return metrics(res, st, "frac_abs")


def analogue_check(b_rs, start_rs, deltas=(-0.2, -0.1, 0.0, 0.1, 0.2), edge_over_rs=EDGE_OVER_RS):
    """
    Swept angle of one ray against its impact parameter b: GR geodesic (quadrature) vs a ray of the optical analogue
    whose index is built for the design b0 (no dispersion).  The angle is measured inside r < R_c: the device radius
    (outside it the optical ray is straight by construction) or, without a device, the start radius.  The analogue ray
    'b' is launched with the offset whose orbit has impact parameter b (Bouguer invariant, Device.launch_y).
    Returns the rows (b, GR, optical), the ratio of the slopes d(angle)/db and R_c.
    """
    from scipy.integrate import quad
    R0, b0 = 2 * start_rs, 2 * b_rs
    cfg = dict(b=b0, r_start=R0, r_edge=None if edge_over_rs is None else 2.0 * edge_over_rs, A=1.0, B=0.0,
               group=True, lam0=550.0)
    obh = o.Device(OpticalBlackHoleDispersive(mode="schwarzschild", b_inf=b0, r_start=R0, p0_norm=o.P0_NORM,
                                              cauchy_a=1.0, cauchy_b=0.0), cfg)
    Rc = min(cfg["r_edge"], R0) if cfg["r_edge"] is not None else R0

    def gr(b):
        rmin = max(np.roots([1, 0, -b * b, 2 * b * b]).real[np.isreal(np.roots([1, 0, -b * b, 2 * b * b]))])
        f = lambda r: 1 - 2 / r
        um = np.sqrt(Rc - rmin)
        return 2 * quad(lambda u: (b / ((rmin + u * u) ** 2 * np.sqrt(1 - b * b * f(rmin + u * u) / (rmin + u * u) ** 2)))
                        * 2 * u, 0, um, epsabs=1e-11, epsrel=1e-11, limit=400)[0]

    def opt(b):
        y = obh.launch_y(b)
        x = np.array([[-np.sqrt(R0 ** 2 - y * y), y, 0.0]]); v = np.array([[1.0, 0, 0]])
        lam, alive = np.array([550.0]), np.array([True])
        t, tot, ph = 0.0, 0.0, np.arctan2(x[0, 1], x[0, 0])
        while t < 2000:
            o.advance(obh, x, v, lam, alive, 0.01, cfg); t += 0.01
            p = np.arctan2(x[0, 1], x[0, 0])
            if np.linalg.norm(x[0]) < Rc:
                tot += abs((p - ph + np.pi) % (2 * np.pi) - np.pi)
            ph = p
            if np.linalg.norm(x[0]) > R0 and x[0] @ v[0] > 0 and t > 5:
                break
        return tot
    rows = [(b0 + d, gr(b0 + d), opt(b0 + d)) for d in deltas]
    k = len(rows) // 2
    slope = lambda i: (rows[k + 1][i] - rows[k - 1][i]) / (rows[k + 1][0] - rows[k - 1][0])
    return rows, slope(2) / slope(1), Rc


def _paper_rc():
    F = float(PAPER_FONT_PT)
    return {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
            "font.size": F, "axes.labelsize": F, "axes.titlesize": F, "xtick.labelsize": F - 1,
            "ytick.labelsize": F - 1, "legend.fontsize": F - 1.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
            "lines.markersize": 3.5, "axes.labelpad": 2.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
            "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "ps.fonttype": 42}


def comparison_figure(arows, rows, floor, a, l_fourier, out, dpi=400, Rc=None):
    """(a) analogue vs geodesic, (b) deformation vs packet size, (c) smallest realisable packet vs hole size.
    White, PAPER_FIG_WIDTH_IN x PAPER_FIG_HEIGHT_IN, PNG + PDF; the panel titles go to comparison_captions.txt."""
    RS = 2 * a.bh_size
    W, H = float(PAPER_FIG_WIDTH_IN), float(PAPER_FIG_HEIGHT_IN)
    C_GR, C_OPT0, C_OPT, C_DIF = "#1f77b4", "#2ca02c", "#d62728", "#9467bd"
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        left, right, gap, bot, top = 0.52, 0.08, 0.50, 0.42, 0.10        # inches
        pw = (W - left - right - 2 * gap) / 3
        ax = [fig.add_axes([(left + k * (pw + gap)) / W, bot / H, pw / W, (H - bot - top) / H]) for k in range(3)]

        bb = np.array([r[0] for r in arows])
        ax[0].plot(bb, [r[1] for r in arows], "o-", color=C_GR, label="GR geodesic")
        ax[0].plot(bb, [r[2] for r in arows], "s-", color=C_OPT0, label="optical analogue")
        ax[0].axvline(2 * a.b_over_rs, color="0.5", ls="--", lw=0.7)
        ax[0].set_xlabel(r"impact parameter $b/M$")
        ax[0].set_ylabel("swept angle (rad)" if Rc is None else rf"swept angle in $r < {Rc:g}\,M$ (rad)")
        ax[0].legend(loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.2)

        R = np.array([[r[0]] + [r[k]["par1"] / r[k]["par0"] for k in (2, 3, 4)] for r in rows])
        lab = ["GR", r"optical, $B = 0$", rf"optical, $B = {a.B:g}$ nm$^2$"]
        for k, cc in enumerate((C_GR, C_OPT0, C_OPT)):
            ax[1].plot(R[:, 0], R[:, 1 + k], "o-", color=cc, label=lab[k], ls="--" if k == 1 else "-")
        ax[1].set_xscale("log"); ax[1].set_yscale("log")
        ax[1].axhline(1, color="k", lw=0.5)
        ax[1].set_ylim(0.8, max(80.0, 4.0 * np.nanmax(R[:, 1:])))          # room for the legend above the curves
        x0_, x1_ = R[:, 0].min() / 1.25, R[:, 0].max() * 1.25
        ax[1].set_xlim(x0_, x1_)
        from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
        cand = np.array([1, 2, 5]) * 10.0 ** np.arange(-6, 3)[:, None]
        cand = np.sort(cand.ravel())
        ax[1].xaxis.set_major_locator(FixedLocator(cand[(cand >= x0_) & (cand <= x1_)]))
        ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax[1].xaxis.set_minor_formatter(NullFormatter())
        xf = l_fourier / RS * (a.width / a.length)
        if xf > x0_:
            ax[1].axvspan(x0_, xf, color="0.9", lw=0, zorder=0)
            ax[1].axvline(xf, color="0.5", ls="--", lw=0.7)
            ax[1].text(np.sqrt(x0_ * xf), 0.1, "Fourier limit", transform=ax[1].get_xaxis_transform(), rotation=90,
                       ha="center", va="bottom", fontsize=PAPER_FONT_PT - 2, color="0.35")
        ax[1].set_xlabel(r"packet width / $R_S$")
        ax[1].set_ylabel(r"length $\sigma_L$ (final / initial)")
        ax[1].legend(loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)

        F = np.array(floor)
        ax[2].plot(F[:, 0] * 2, F[:, 1], "o-", color=C_OPT, label="shortest packet (dispersion)")
        ax[2].plot(F[:, 0] * 2, F[:, 2], "s-", color=C_DIF, label="narrowest packet (diffraction)")
        ax[2].set_xscale("log"); ax[2].set_yscale("log")
        ax[2].set_xlabel(r"hole size $R_S$ ($\mu$m)")
        ax[2].set_ylabel(r"packet size / $R_S$")
        ax[2].legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.2)
        from matplotlib.ticker import LogLocator
        ax[2].xaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax[2].yaxis.set_major_locator(LogLocator(base=10, numticks=6))

        for k, a_ in enumerate(ax):
            a_.grid(alpha=0.25, lw=0.4, which="major")
            fig.text((left + k * (pw + gap) - 0.47) / W, 1 - 0.04 / H, f"({'abc'[k]})", fontweight="bold",
                     ha="left", va="top")
        base = os.path.splitext(out)[0]
        fig.savefig(base + ".png", dpi=dpi)
        fig.savefig(base + ".pdf", dpi=dpi)
        plt.close(fig)
    cap = (f"GR vs optical wavepacket: b/R_S = {a.b_over_rs:g}, start = {a.start_over_rs:g} R_S, M = {a.bh_size:g} um, "
           f"A = {a.A:g}, B = {a.B:g} nm^2, spectrum {a.lam0:g} +- {a.lam_sigma:g} nm, diffraction "
           f"{'on' if a.diffraction else 'off'}. "
           + (f"Optical device of radius {a.edge_over_rs:g} R_S in vacuum (no dispersion outside), packet created at "
              f"t = 0 at the start radius; " if a.edge_over_rs is not None else "Unbounded dispersive medium; ")
           + f"GR spectrum measured {'at the start point' if a.emit_at_start else 'at infinity'}. "
           f"(a) Swept angle of one ray against its impact parameter"
           + (f", inside r < {Rc:g} M" if Rc is not None else "")
           + f": the optical analogue (index built for b = {2 * a.b_over_rs:g} M, dashed line) equals the geodesic only "
           f"at the design b. "
           f"(b) Final / initial rms length of the packet along its motion against the packet-to-hole size ratio (the "
           f"length scales with the width); shaded: shorter than the Fourier limit of the spectrum, not realisable "
           f"optically. (c) Smallest packet that an optical hole of size R_S can keep (dispersion + Fourier limit) and "
           f"smallest width (diffraction over the path), both relative to R_S: proportional to R_S^(-1/2).")
    with open(os.path.join(os.path.dirname(out) or ".", "comparison_captions.txt"), "w") as fh:
        fh.write(cap + "\n")
    print(f"\nSaved {base}.png, {base}.pdf and comparison_captions.txt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bh-size", type=float, default=BH_SIZE_UM, help="M [um] of the (optical) black hole")
    p.add_argument("--b-over-rs", type=float, default=B_OVER_RS)
    p.add_argument("--start-over-rs", type=float, default=START_OVER_RS)
    p.add_argument("--A", type=float, default=CAUCHY_A, help="Cauchy A")
    p.add_argument("--B", type=float, default=CAUCHY_B, help="Cauchy B [nm^2]")
    p.add_argument("--lam0", type=float, default=LAMBDA0_NM)
    p.add_argument("--lam-sigma", type=float, default=LAMBDA_SIGMA_NM, help="spectral width of the packet [nm]")
    p.add_argument("--length", type=float, default=PACKET_LENGTH_UM, help="reference packet length [um] (scale 1)")
    p.add_argument("--width", type=float, default=PACKET_WIDTH_UM, help="reference packet width [um] (scale 1)")
    p.add_argument("--scales", type=lambda s: [float(x) for x in s.split(",")], default=list(PACKET_SCALES))
    p.add_argument("--n", type=int, default=N_PHOTONS)
    p.add_argument("--diffraction", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--edge-over-rs", type=lambda s_: None if s_.lower() == "none" else float(s_), default=EDGE_OVER_RS,
                   help="radius of the optical device / R_S, vacuum outside (default: the 3-D programs', %(default)s); "
                        "'none' = the old unbounded dispersive medium")
    p.add_argument("--emit-at-start", action=argparse.BooleanOptionalAction, default=EMIT_AT_START,
                   help="GR: spectrum measured at the start point (default: the 3-D programs', %(default)s)")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    M, RS = a.bh_size, 2 * a.bh_size
    E, EM = a.edge_over_rs, a.emit_at_start
    l_fourier = (a.lam0 * 1e-3) ** 2 / (4 * np.pi * a.lam_sigma * 1e-3)
    print(f"black hole M = {M} um (R_S = {RS} um), b/R_S = {a.b_over_rs}, start = {a.start_over_rs} R_S, "
          f"diffraction {'ON' if a.diffraction else 'OFF'}")
    print(f"Fourier limit of a {a.lam_sigma:g} nm spectrum: packet length >= {l_fourier:.3f} um = {l_fourier / RS:.3f} R_S")
    print("model (as the 3-D programs): optical " + (f"device of radius {E:g} R_S in vacuum, packet created at the start "
          f"radius in vacuum" if E is not None else "unbounded dispersive medium (old model)") + "; GR spectrum measured "
          + ("at the start point" if EM else "at infinity") + "; every run lasts until the central ray is back at the "
          "start radius")

    # ------------------------------------------------------------- 0) analogue vs geodesic
    print("\n[0] Optical analogue vs true geodesic (swept angle of one ray, no dispersion). The index is built for "
          f"b = {2 * a.b_over_rs:g} M:")
    arows, ratio, Rc = analogue_check(a.b_over_rs, a.start_over_rs, edge_over_rs=E)
    print(f"    (swept angle inside r < {Rc:g} M" + (": the device; outside it the optical ray is straight)" if E is not None
                                                   else ")"))
    print(f"{'b [M]':>7} | {'GR geodesic':>11} | {'optical ray':>11} | {'difference':>10}")
    for b, x, y in arows:
        print(f"{b:7.2f} | {x:11.4f} | {y:11.4f} | {y - x:+10.4f}" + ("   <- design b" if abs(b - 2 * a.b_over_rs) < 1e-9 else ""))
    print(f"    -> differential deflection d(angle)/db of the analogue = {ratio:.2f} x that of the true geodesics")

    # ------------------------------------------------------------- 1) packet-size sweep
    print("\n[1] Same packet-to-hole ratio in GR and in the optical hole (final/initial rms length along the motion; "
          "this measure includes the geometric arc):")
    print(f"{'width/R_S':>9} {'length/R_S':>10} | {'GR':>7} | {'optical B=0':>11} | {'optical B=%g' % a.B:>14} | "
          f"{'dispersive lag (B) [um]':>23} | absorbed GR / B=0 / B")
    rows = []
    for sc in a.scales:
        L, W = a.length * sc, a.width * sc
        gr = run_gr(M, a.b_over_rs, a.start_over_rs, L, W, a.n, a.lam0, a.lam_sigma, a.diffraction, a.seed, EM)
        o0 = run_opt(M, a.b_over_rs, a.start_over_rs, L, W, a.n, a.lam0, a.lam_sigma, a.A, 0.0, a.diffraction, a.seed,
                     edge_over_rs=E)
        o1 = run_opt(M, a.b_over_rs, a.start_over_rs, L, W, a.n, a.lam0, a.lam_sigma, a.A, a.B, a.diffraction, a.seed,
                     edge_over_rs=E)
        rows.append((W / RS, L / RS, gr, o0, o1))
        r = lambda m: m["par1"] / m["par0"]
        print(f"{W / RS:9.3g} {L / RS:10.3g} | {r(gr):7.2f} | {r(o0):11.2f} | {r(o1):14.2f} | "
              f"{(o1['lag'] - o0['lag']) * M:23.2f} | {100 * gr['absorbed']:4.1f}% / {100 * o0['absorbed']:4.1f}% / "
              f"{100 * o1['absorbed']:4.1f}%" + ("   (shorter than the Fourier limit)" if L < l_fourier else ""))

    # ------------------------------------------------------------- 2) dispersion floor vs black-hole size
    print("\n[2] Dispersive dephasing and the smallest packet an optical hole of a given size can keep")
    Ls, Ws = 0.1 * a.length, 0.1 * a.width          # small packet: isolates the dispersion from the geometric arc
    cs = []
    for sl in (50.0, 100.0):
        rs_ = min(3.0, (a.lam0 - 250.0) / sl)
        l1 = run_opt(M, a.b_over_rs, a.start_over_rs, Ls, Ws, a.n, a.lam0, sl, a.A, a.B, False, a.seed, rs_, E)["lag"]
        l0 = run_opt(M, a.b_over_rs, a.start_over_rs, Ls, Ws, a.n, a.lam0, sl, a.A, 0.0, False, a.seed, rs_, E)["lag"]
        cs.append((l1 - l0) / 4.0 / sl)              # rms lag [M] per nm of spectral sigma (lag is quoted over +-2 sigma)
        print(f"    sigma_lambda = {sl:5.0f} nm : red-to-blue lag over +-2 sigma = {(l1 - l0):.3f} M = {(l1 - l0) * M:.2f} um "
              f"-> rms lag per nm = {cs[-1]:.4f} M/nm")
    c = float(np.mean(cs))
    K = (a.lam0 * 1e-3) ** 2 / (4 * np.pi) * 1e3     # sigma_0[um] = K / sigma_lambda[nm]   (Fourier limit)
    path_fac = 2 * a.start_over_rs * 2               # path ~ 2 r_start [M]
    print(f"    (linear in the bandwidth: c = {c:.4f} M per nm; the lag in units of M does not depend on the hole size)")
    print(f"\n{'M [um]':>10} {'R_S':>9} | {'best sigma_lambda':>17} {'smallest final length':>22} {'= R_S':>9} | "
          f"{'min. width (diffraction)':>24} {'= R_S':>9}")
    sizes = [M, 10 * M, 100 * M, 1000 * M, 1.5e9 / 1.0]
    floor = []
    for Mi in sizes:
        sl_best = np.sqrt(K / (c * Mi))
        s_min = np.sqrt(2 * K * c * Mi)
        w_min = np.sqrt(a.lam0 * 1e-3 * path_fac * Mi / (4 * np.pi))
        floor.append((Mi, s_min / (2 * Mi), w_min / (2 * Mi)))
        print(f"{Mi:10.4g} {fmt_len(2 * Mi):>9} | {sl_best:14.3g} nm {fmt_len(s_min):>22} {s_min / (2 * Mi):9.3g} | "
              f"{fmt_len(w_min):>24} {w_min / (2 * Mi):9.3g}")
    print("    (last row: a 1.5 km black hole with the same dispersive medium, only to show the trend; there the "
          "dispersion is absent anyway)")

    # ------------------------------------------------------------- figure
    comparison_figure(arows, rows, floor, a, l_fourier, os.path.join(a.outdir, "comparison_gr_vs_optical.png"), Rc=Rc)


if __name__ == "__main__":
    main()
