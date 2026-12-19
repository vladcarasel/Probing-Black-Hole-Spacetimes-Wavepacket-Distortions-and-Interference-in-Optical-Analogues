#!/usr/bin/env python3
"""
3D wavepacket evolution around a Schwarzschild black hole from the GR equations.

Geometric-optics model of a wavepacket
--------------------------------------
The packet is an ensemble of N photons (rays): a 3D Gaussian cloud of starting
positions (longitudinal width SIGMA_LONG, transverse widths SIGMA_PERP in x/y/z),
all travelling in the same direction, each with its own asymptotic wavelength
drawn from a Gaussian spectrum. Every photon follows its own exact null
geodesic of the Schwarzschild metric (G = c = 1, lengths in units of M,
r_s = 2M, photon sphere 3M, critical impact parameter 3*sqrt(3) M = 5.196 M):

    ds^2 = -(1-2M/r) dt^2 + dr^2/(1-2M/r) + r^2 dOmega^2

    (dr/dl)^2 = E^2 - (L^2/r^2)(1 - 2M/r)        E, L conserved, b = L/E
    dphi/dl   = L / r^2                          (motion stays in a plane
    dt/dl     = E / (1 - 2M/r)                    through the BH centre)

which is integrated in *coordinate time t* (all photons synchronised, so a
snapshot really is "the packet at time t" for a distant observer):

    dr/dt = p_r f,   dp_r/dt = L^2 (r^-3 - 3M r^-4) f,   dphi/dt = L f / r^2,
    f = 1 - 2M/r,  p_r = dr/dl,  (E = 1)

Every photon has its own orbital plane (its own position and impact vector),
so the packet is a genuine 3D object that gets lensed, sheared and stretched.
Photons with b < b_crit are swallowed (they are hidden once r < CAPTURE_RADIUS).

Gravitational shift
-------------------
A static observer at radius r measures   nu_loc = nu_inf / sqrt(1 - 2M/r)
(blueshift while falling in, redshift again while climbing out; it returns to
nu_inf at large r). Each photon is coloured with the wavelength that a local
static observer would measure,  lambda_loc = lambda_inf * sqrt(1 - 2M/r)
(times SHIFT_GAIN in the exponent if you want to exaggerate it). A distant
observer never sees this colour - it is a graphical way of showing the shift.

Where the packet comes from: it is CREATED at t = 0 at the start radius (START_OVER_RS), collimated, with the
local direction +x; nothing is propagated in from infinity.  With EMIT_AT_START (default) it is emitted there as by
a static source: the spectrum LAMBDA_CENTER +- LAMBDA_SIGMA is the one measured at the start point and the shift is
given relative to the emission, nu_loc/nu_emit = sqrt(f(r_start)/f(r)), lambda_loc = lambda_emit sqrt(f(r)/f(r_start)).

Outputs (in --outdir): overview (all snapshots in the scene), snapshot grid
(packet shape + contents at points along the central geodesic), time series
(shift, packet size, captured fraction) and optionally a GIF.

    python gr_wavepacket_3d.py                  # ~1 solar-mass hole (R_S = 3 km), packet a few um (realistic: eps << 1)
    python gr_wavepacket_3d.py --b-over-rs 2.8 --packet-width 2.0 --n 4000
    python gr_wavepacket_3d.py --gif            # also make an animation (4 panels, physical units)
    python gr_wavepacket_3d.py --bh-size 2.5    # shrink to the old lab/optical-analogue-scale hole (packet becomes
                                                 # comparable to R_S; deformation is then visible without exaggeration)
    python gr_wavepacket_3d.py --vis-scale 1    # turn OFF the display exaggeration, show the packet at its true
                                                 # (for a real hole: far too small to see) size

Scaling rule (shared with optical_wavepacket_3d.py): the trajectory is set by ratios to R_S = 2M (b/R_S, start/R_S),
never by absolute lengths. The packet keeps its PHYSICAL size, so changing --bh-size changes only the size of the
packet relative to the hole and therefore how strongly it is stretched, not the curvature that it explores.
The run writes setup.json; the GR and optical runs must show identical b_over_RS / start_over_RS.

Realistic default + display-only exaggeration: BH_SIZE_UM now defaults to a real ~1 solar-mass hole (R_S ~ 3 km),
with the packet at its true, independent physical size (a few um) - so packet/R_S ~ 1e-9, exactly as it would be
for a real black hole. At that ratio the packet is literally invisible next to the hole, so the OVERVIEW-style
panels that show the packet in the same frame as the hole (the 3D scene / orbital-plane panels of fig_overview,
and the top-left panel of the GIF) draw the cloud's offset from its own centre magnified by a constant factor
VIS_SCALE (auto-computed, printed in [setup], stored in setup.json, overridable with --vis-scale). This ONLY
moves points on the page: the geodesics, the physical packet size and every number reported (sigma, ratios,
lags, ...) are computed and printed at the real, unscaled size. The per-snapshot zoom panels (fig_snapshots,
and the co-moving panels of the GIF) already auto-zoom to the packet's own extent, so they need no exaggeration
and show the true shape at any scale.
Requires numpy, matplotlib (Pillow for --gif).
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

# =============================================================================
# PARAMETERS  (all also available on the command line, see --help)
# =============================================================================
# ---- OUTPUT LAYOUT ----------------------------------------------------------------------------------
COMBINE_OVERVIEW_TIMESERIES = True   # True: draw the overview scene and the (packet-size) time series panel in
                                      #   ONE combined figure; False: keep them as separate figures (default).
                                      #   The snapshot grid (fig_snapshots) is always its own separate figure.
PAPER_STYLE = True                    # True: figures for a paper -- white, drawn at their PRINTED size (fonts
                                      #   PAPER_FONT_PT), saved as PNG and PDF (+ paper_captions.txt with the text
                                      #   that the old figures printed as titles).  False: the previous dark figures
                                      #   (now also saved as PDF).  Command line: --paper / --no-paper.
SIZE_AXIS = "linear"                  # packet-size time series: "linear" or "log" (use log when the sizes span
                                      # several decades, e.g. a mm-wide but 30 um long packet); the unit is um,
                                      # or mm when the packet grows beyond 1 mm.  CLI: --size-axis
COLOUR_STRETCH = "auto"               # colours of the packet's wavelengths in the paper figures: "on" = stretch the
                                      # spectrum (lambda0 +- 2 sigma) over the whole violet..red range so a narrow
                                      # spectrum is not one single colour; the colour bar then shows the stretched
                                      # colours next to the TRUE ones.  "off" = true colours.  "auto" = "on" when
                                      # 4 sigma < COLOUR_STRETCH_BELOW_NM.  CLI: --colour-stretch
COLOUR_STRETCH_BELOW_NM = 150.0
PAPER_FIG_WIDTH_IN = 7.0              # full text width [in]: 7.0 for two-column journals, ~6.3 for A4 one-column
PAPER_COL_WIDTH_IN = 3.4              # one column [in] (the packet-size-vs-time plot)
PAPER_FONT_PT = 9.0                   # text size at the printed size [pt] (tick labels 1 pt smaller)
T_MAX = 500                          # None: automatic run length (until the central photon returns to the start
                                      #   radius or is captured; extended 10x past that point if it returns, so the
                                      #   far-field panels can show it relaxing back to nu_inf). Set to a coordinate
                                      #   time [M] to actually stop the integration there instead -- every figure
                                      #   (overview, snapshots, time series, GIF) is then built from that shorter run,
                                      #   not from a cropped view of the longer one.

# ---- PHYSICAL SETUP: identical block in gr_wavepacket_3d.py and optical_wavepacket_3d.py --------------
# The trajectory is fixed by DIMENSIONLESS ratios to R_S = 2M, so the GR and the optical run always explore the
# same curvature / the same n-profile region. Only the *physical size* of the black hole (and hence the size of
# the packet relative to it) changes with BH_SIZE_UM.
BH_SIZE_UM = 1.5e10         # M = GM/c^2 as a length [um] (R_S = 2M).  1.5e9 um = 1.5 km, the gravitational radius
                           #   of a real ~1 solar-mass hole (R_S ~ 3 km); for the old lab/optical-analogue scale
                           #   (packet comparable to the hole) use --bh-size 2.5
B_OVER_RS = 8.0            # impact parameter / R_S  (b = B_OVER_RS * 2M). Keep it equal in both programs.
                           #   (sign = rotation sense for Kerr-Newman; GR critical value: 3*sqrt(3)/2 = 2.598)
START_OVER_RS = 30.0       # starting radius of the packet centre / R_S.  The packet is CREATED there at t = 0
                           #   (collimated, local direction +x); it is not propagated in from infinity.
EMIT_AT_START = True       # True: the packet is emitted at the start point, as by a static source there: LAMBDA_CENTER
                           #   +- LAMBDA_SIGMA is the spectrum measured THERE, and frequencies are given relative to the
                           #   emission (nu_loc/nu_emit = sqrt(f(r_start)/f(r)), f = 1 - 2M/r).  False: the previous
                           #   convention, the spectrum is the one at infinity (as if the light had fallen in from far
                           #   away, already blueshifted by 1/sqrt(f(r_start)) at the start), nu_loc/nu_inf.
PACKET_LENGTH_UM = 3.75    # PHYSICAL rms length of the packet along its motion [um] - a real, independent optical/
                           #   photon wavepacket size; NOT scaled to the hole (see BH_SIZE_UM above)
PACKET_WIDTH_UM = 1.5      # PHYSICAL rms width across its motion (both directions) [um]
N_PHOTONS = 3000         # rays in the packet
LAMBDA_CENTER = 550.0    # nm, centre wavelength (at the start point with EMIT_AT_START, else at infinity)
LAMBDA_SIGMA = 100.0      # nm (the optical wavepacket code uses 100; 40 makes the shift easier to see)
SHIFT_GAIN = 1.0         # 1 = exact static-observer shift; >1 exaggerates the colour change
N_SNAPSHOTS = 8          # snapshots, equally spaced (arc length) along the central geodesic
N_FRAMES = 121           # stored time frames (also used for the time series / GIF)
DT_MAX = 0.02            # RK4 time step [M]
CAPTURE_RADIUS = 2.1     # photons inside this radius are treated as absorbed [M]
SEED = 7
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "gr_wavepacket_3d")
VIEW = (24, -62)         # camera (elevation, azimuth) in degrees

# ---- DISPLAY-ONLY packet exaggeration (does not touch the physics) ------------------------------------
# At a realistic BH size the packet (a few um) is ~1e-9 of R_S: invisible next to the hole. In the panels that
# show the packet in the SAME frame as the hole (fig_overview, GIF top-left), each photon's OFFSET from the
# packet centre is multiplied by VIS_SCALE purely for the picture. The geodesics, sizes and every printed /
# saved number use the real, unscaled packet. VIS_SCALE=None -> auto (packet drawn at ~VIS_TARGET_FRAC of the
# view width); override with --vis-scale (1 = off, true size).
VIS_TARGET_FRAC = 0.035
VIS_MAX_FRAC = 0.06          # ... but never so much that the LARGEST packet of the snapshots (e.g. a long dispersed
                             #   optical packet in a large device) is drawn larger than this x the start radius (rms)
VIS_SCALE = None



# =============================================================================
# Physical scale bookkeeping (identical in both programs)
# =============================================================================
C_LIGHT = 2.99792458e8      # m/s


def fmt_len(x_um):
    """Length given in micrometres -> string with a sensible SI unit."""
    a = abs(x_um)
    if a == 0:
        return "0"
    for unit, f in (("km", 1e9), ("m", 1e6), ("mm", 1e3), ("\u00b5m", 1.0), ("nm", 1e-3), ("pm", 1e-6)):
        if a >= f:
            v = f"{x_um / f:.3g}"
            return f"{(f'{x_um / f:.0f}' if 'e+' in v else v)} {unit}"     # 6000 km, not 6e+03 km
    return f"{x_um:.2g} \u00b5m"


def fmt_time(t_M, M_um):
    """Time in units of M/c -> string in seconds with an SI prefix."""
    t = t_M * M_um * 1e-6 / C_LIGHT
    a = abs(t)
    if a == 0:
        return "0"
    for unit, f in (("s", 1.0), ("ms", 1e-3), ("\u00b5s", 1e-6), ("ns", 1e-9), ("ps", 1e-12), ("fs", 1e-15), ("as", 1e-18)):
        if a >= f:
            return f"{t / f:.3g} {unit}"
    return f"{t:.2g} s"


def derive_geometry(cfg):
    """The ONLY place where the geometry (in units of M) is derived from the physical setup."""
    M = cfg["M_um"]
    cfg["b"] = cfg["b_over_rs"] * 2.0                    # b / R_S is exactly B_OVER_RS, whatever BH_SIZE_UM
    cfg["r_start"] = cfg["start_over_rs"] * 2.0
    cfg["sigma_long"] = cfg["packet_length_um"] / M      # the packet keeps its physical size ...
    cfg["sigma_perp"] = cfg["packet_width_um"] / M       # ... so it is smaller/larger relative to the hole
    # rms diffraction angle of a minimum-uncertainty packet of rms width sigma_perp and wavelength lambda0
    cfg["sigma_theta"] = cfg["lam0"] * 1e-3 / (4.0 * np.pi * cfg["packet_width_um"])
    # display-only exaggeration for the shared-frame panels (fig_overview, GIF top-left): magnify each photon's
    # offset from the packet centre so the cloud is visible next to the hole. Never shrinks it (floor of 1x).
    if cfg.get("vis_scale") is None:
        actual = max(cfg["sigma_long"], cfg["sigma_perp"])
        target = VIS_TARGET_FRAC * cfg["r_start"]
        cfg["vis_scale"] = max(1.0, target / actual) if actual > 0 else 1.0
    return cfg


def physical_setup(cfg, outdir, kind):
    M = cfg["M_um"]
    RS = 2.0 * M
    lam0_um = cfg["lam0"] * 1e-3
    s = dict(program=kind, M_um=M, R_S_um=RS, b_over_RS=cfg["b"] / 2.0, b_um=cfg["b"] * M,
             start_over_RS=cfg["r_start"] / 2.0, packet_length_um=cfg["packet_length_um"],
             packet_width_um=cfg["packet_width_um"], packet_length_over_RS=cfg["sigma_long"] / 2.0,
             packet_width_over_RS=cfg["sigma_perp"] / 2.0, lambda0_over_RS=lam0_um / RS)
    print(f"[setup] M = {fmt_len(M)}  (R_S = {fmt_len(RS)}) | b = {s['b_over_RS']:+.3f} R_S = {fmt_len(s['b_um'])} | "
          f"start = {s['start_over_RS']:g} R_S | packet sigma = {fmt_len(cfg['packet_length_um'])} x "
          f"{fmt_len(cfg['packet_width_um'])} = {s['packet_length_over_RS']:.3g} x {s['packet_width_over_RS']:.3g} R_S")
    path_um = 2.0 * cfg["r_start"] * M                     # rough path length of the packet
    spread_um = cfg["sigma_theta"] * path_um
    l_fourier = (lam0_um ** 2 / (4 * np.pi * cfg["lam_sigma"] * 1e-3)) if cfg.get("lam_sigma", 0) > 0 else 0.0
    s.update(diffraction_angle_rad=cfg["sigma_theta"], diffraction_spread_over_width=spread_um / cfg["packet_width_um"],
             fourier_length_over_RS=l_fourier / RS, diffraction_on=bool(cfg.get("diffraction", False)))
    print(f"[setup] packet/hole ratios: length/R_S = {s['packet_length_over_RS']:.3g}, width/R_S = {s['packet_width_over_RS']:.3g}"
          f"   (a real black hole has both << 1; the smallest length this spectrum allows is {l_fourier / RS:.3g} R_S)")
    s["vis_scale"] = cfg["vis_scale"]
    if cfg["vis_scale"] > 1.0 + 1e-9:
        print(f"[setup] packet is too small to see at this hole size: the shared-frame panels (3D scene, orbital-plane "
              f"view, GIF top-left) draw each photon's offset from the packet centre x{cfg['vis_scale']:.3g} for "
              f"visibility ONLY \u2014 the geodesics and every printed/saved size use the real, unscaled packet "
              f"(override with --vis-scale)")
    print(f"[setup] diffraction {'ON' if cfg.get('diffraction') else 'OFF'}: a packet of width {fmt_len(cfg['packet_width_um'])} at "
          f"lambda0 = {cfg['lam0']:g} nm spreads by ~{cfg['sigma_theta'] * 1e3:.1f} mrad = {fmt_len(spread_um)} over the path "
          f"({spread_um / cfg['packet_width_um']:.2g} x its width)"
          + ("" if cfg.get("diffraction") or spread_um < 0.3 * cfg["packet_width_um"] else
             "  -> the pure ray picture UNDERESTIMATES the transverse spreading (use --diffraction)"))
    if abs(s["b_over_RS"]) * 2.0 >= cfg["r_start"]:
        print("[setup] WARNING: |b| >= start radius, the packet does not start on a valid orbit")
    if lam0_um / RS > 0.2:
        print(f"[setup] WARNING: lambda0/R_S = {lam0_um / RS:.2f}: the black hole is too small for the ray (geometric-optics) "
              "picture to be accurate")
    lam_sig = cfg.get("lam_sigma", 0.0) * 1e-3
    if lam_sig > 0:
        l_min = lam0_um ** 2 / (4 * np.pi * lam_sig)
        if cfg["packet_length_um"] < l_min:
            print(f"[setup] WARNING: packet length {fmt_len(cfg['packet_length_um'])} is shorter than the Fourier limit "
                  f"{fmt_len(l_min)} of a {cfg['lam_sigma']:g} nm wide spectrum")
    import json, os
    with open(os.path.join(outdir, "setup.json"), "w") as fh:
        json.dump(s, fh, indent=2)
    return s


def stamp(fig, cfg):
    """Footer with the physical scale, added to every figure."""
    M = cfg["M_um"]
    vis = cfg.get("vis_scale", 1.0)
    tail = f"   (packet shown \u00d7{vis:.2g} actual size where drawn next to the hole)" if vis > 1.0 + 1e-9 else ""
    fig.text(0.01, 0.004, f"M = {fmt_len(M)}   R_S = {fmt_len(2 * M)}   b = {cfg['b'] / 2.0:+.2f} R_S   "
             f"start = {cfg['r_start'] / 2.0:g} R_S   packet \u03c3 = {fmt_len(cfg['packet_length_um'])} \u00d7 "
             f"{fmt_len(cfg['packet_width_um'])}{tail}", color="#aaaaaa", fontsize=8, ha="left", va="bottom")

# =============================================================================
# Colours
# =============================================================================
def wavelength_to_rgb(wl):
    """Same HSV mapping as the wavepacket code; UV/IR fade to dark instead of staying vivid."""
    wl = np.asarray(wl, dtype=float)
    wc = np.clip(wl, 380, 750)
    hue = 0.75 - (wc - 380) / (750 - 380) * 0.75
    val = np.ones_like(hue)
    val = np.where(wl < 380, np.clip(1 - (380 - wl) / 140.0, 0.25, 1.0), val)
    val = np.where(wl > 750, np.clip(1 - (wl - 750) / 200.0, 0.25, 1.0), val)
    return hsv_to_rgb(np.stack([hue, np.ones_like(hue), val], axis=-1))

def colour_window(cfg):
    """(lo, hi) in nm: the real wavelengths spread over the whole colour range, or None (true colours)."""
    mode = cfg.get("colour_stretch", COLOUR_STRETCH)
    lo, hi = cfg["lam0"] - 2.0 * cfg["lam_sigma"], cfg["lam0"] + 2.0 * cfg["lam_sigma"]
    if mode == "off" or hi <= lo or (mode == "auto" and hi - lo >= COLOUR_STRETCH_BELOW_NM):
        return None
    return float(lo), float(hi)


def display_rgb(wl, win):
    """Colour of a real wavelength: its true colour (win None), or stretched so that win spans violet..red."""
    if win is None:
        return wavelength_to_rgb(wl)
    lo, hi = win
    return wavelength_to_rgb(380.0 + (np.clip(np.asarray(wl, float), lo, hi) - lo) / (hi - lo) * (750.0 - 380.0))



# =============================================================================
# Null geodesics of Schwarzschild, integrated in coordinate time (RK4)
# =============================================================================
def rhs(r, pr, L):
    f = 1.0 - 2.0 / r
    return pr * f, L * L * (1.0 / r ** 3 - 3.0 / r ** 4) * f, L * f / (r * r)


def rk4(r, pr, ph, L, dt):
    k1 = rhs(r, pr, L)
    k2 = rhs(r + 0.5 * dt * k1[0], pr + 0.5 * dt * k1[1], L)
    k3 = rhs(r + 0.5 * dt * k2[0], pr + 0.5 * dt * k2[1], L)
    k4 = rhs(r + dt * k3[0], pr + dt * k3[1], L)
    r = r + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    pr = pr + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ph = ph + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return r, pr, ph


def make_packet(cfg, rng):
    """
    Initial photon cloud at t = 0. Returns r, p_r, L, e1, e2 (orbital-plane basis) and
    the initial offsets. The central photon (index 0) has asymptotic impact parameter b0.
    """
    n = cfg["n"]
    R = cfg["r_start"]
    b0 = cfg["b"]
    # central photon: local direction +x; y chosen so that L/E = b0 exactly (L = r n_t / sqrt(f))
    yc = b0 * np.sqrt(1.0 - 2.0 / R)
    xc = -np.sqrt(R ** 2 - yc ** 2)

    off = np.column_stack([rng.normal(0, cfg["sigma_long"], n),
                           rng.normal(0, cfg["sigma_perp"], n),
                           rng.normal(0, cfg["sigma_perp"], n)])
    off[0] = 0.0
    pos = np.array([xc, yc, 0.0])[None, :] + off

    r = np.linalg.norm(pos, axis=1)
    rhat = pos / r[:, None]
    ndir = np.tile([1.0, 0.0, 0.0], (n, 1))             # propagation direction (local frame)
    if cfg.get("diffraction", False):                   # optional diffraction spread of the packet
        ndir[:, 1:] = rng.normal(0.0, cfg["sigma_theta"], (n, 2))
        ndir[0] = [1.0, 0.0, 0.0]
        ndir /= np.linalg.norm(ndir, axis=1, keepdims=True)
    n_r = np.sum(rhat * ndir, axis=1)
    n_t_vec = ndir - n_r[:, None] * rhat
    n_t = np.linalg.norm(n_t_vec, axis=1)
    e2 = n_t_vec / n_t[:, None]
    f = 1.0 - 2.0 / r
    L = r * n_t / np.sqrt(f)                            # E = 1  ->  L = b
    pr = n_r.copy()                                     # dr/dl = E n_r
    lam = np.clip(rng.normal(cfg["lam0"], cfg["lam_sigma"], n), 250, 900)
    lam[0] = cfg["lam0"]
    return dict(r=r, pr=pr, L=L, e1=rhat, e2=e2, lam=lam, ph=np.zeros(n))


def positions(r, ph, e1, e2):
    return r[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)


def central_track(pk, dt, t_max):
    """Integrate only the central photon to find when it comes back out to R_START."""
    r, pr, ph, L = pk["r"][:1].copy(), pk["pr"][:1].copy(), pk["ph"][:1].copy(), pk["L"][:1]
    e1, e2 = pk["e1"][:1], pk["e2"][:1]
    R0 = pk["r"][0]
    T, P = [0.0], [positions(r, ph, e1, e2)[0]]
    t, captured, returned = 0.0, False, False
    while t < t_max:
        r, pr, ph = rk4(r, pr, ph, L, dt)
        t += dt
        T.append(t)
        P.append(positions(r, ph, e1, e2)[0])
        if r[0] < CAPTURE_RADIUS:
            captured = True
            break
        if r[0] >= R0 and pr[0] > 0 and t > 5:
            returned = True
            break
    return np.array(T), np.array(P), captured, returned


def run(cfg):
    # Defensive defaults: if cfg was built by hand and is missing any of these run-only keys,
    # fall back to the script's own defaults instead of crashing with a KeyError.
    cfg.setdefault("seed", SEED)
    cfg.setdefault("n", N_PHOTONS)
    cfg.setdefault("frames", N_FRAMES)
    cfg.setdefault("dt", DT_MAX)
    cfg.setdefault("t_max", None)

    rng = np.random.default_rng(cfg["seed"])
    pk = make_packet(cfg, rng)
    n = cfg["n"]

    T, P, captured, returned = central_track(pk, 0.02, 2000.0)
    if not returned:
        print("Central photon is captured: showing the evolution up to its capture.")

    # "Extended mode": when the central photon returns to the start radius, the interesting
    # (near-hole) part of the trajectory is over well before the packet has flown back out to a
    # comparable distance on the far side, so the run is extended 10x past that point purely so the
    # far-field panels (time series, GIF gravitational-shift panel) show it relaxing back to nu_inf.
    # T_snap_max marks the end of the "interesting" (near-hole) window used for snapshots and the
    # scene/GIF views; T_end is the full length actually integrated.
    T_snap_max = T[-1] * (1.0 if not returned else 1.02)
    T_end = T_snap_max * (10.0 if returned else 1.0)
    nfr = cfg["frames"]
    if returned:
        nfr = (cfg["frames"] - 1) * 10 + 1

    if cfg["t_max"] is not None:
        # User asked for a specific run length: actually stop the integration there instead of
        # integrating the full automatic (capture/return-based, possibly extended) length and
        # cropping a plot afterwards.
        T_end = cfg["t_max"]
        T_snap_max = min(T_snap_max, T_end)
        nfr = cfg["frames"]
        print(f"[setup] run duration set manually: integrating only to t = {T_end:g} M "
              f"(overriding the automatic capture/return-based length)")

    spf = int(np.ceil(T_end / ((nfr - 1) * cfg["dt"])))
    dt = T_end / ((nfr - 1) * spf)
    print(f"central photon: b = {cfg['b']} M, T_end = {T_end:.1f} M, dt = {dt:.4f} M, "
          f"{(nfr - 1) * spf} RK4 steps x {n} photons")

    r, pr, ph, L = pk["r"].copy(), pk["pr"].copy(), pk["ph"].copy(), pk["L"]
    frames = np.empty((nfr, n, 3), np.float64)
    rr = np.empty((nfr, n), np.float64)
    t0 = time.time()
    for k in range((nfr - 1) * spf + 1):
        if k % spf == 0:
            j = k // spf
            frames[j] = positions(r, ph, pk["e1"], pk["e2"])
            rr[j] = r
        r, pr, ph = rk4(r, pr, ph, L, dt)
    print(f"integration done in {time.time() - t0:.1f} s")
    times = np.linspace(0, (nfr - 1) * spf * dt, nfr)
    return dict(times=times, pos=frames, r=rr, lam=pk["lam"], L=L, T_end=T_end,
                T_snap_max=T_snap_max, central_returned=returned)


# =============================================================================
# Diagnostics
# =============================================================================
def local_wavelength(lam, r, gain, r_ref=None):
    """lambda measured by a static observer at r, for a wavelength `lam` measured by a static observer at r_ref
    (None: at infinity):  lam * (f(r)/f(r_ref))^(gain/2),  f = 1 - 2/r."""
    f = np.clip(1.0 - 2.0 / np.asarray(r, float), 1e-6, None)
    f_ref = 1.0 if r_ref is None else 1.0 - 2.0 / r_ref
    return lam * (f / f_ref) ** (0.5 * gain)


def choose_snapshots(res, k):
    """Frames whose central-photon positions are equally spaced in path length, within the
    interesting (near-hole) window T_snap_max -- excludes the extended far-field tail, if any."""
    pc = res["pos"][:, 0, :].astype(float)
    valid = res["times"] <= res["T_snap_max"]
    pc_valid = pc[valid]
    seg = np.linalg.norm(np.diff(pc_valid, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    target = np.linspace(0, s[-1], k)
    idx = np.array([int(np.argmin(np.abs(s - t))) for t in target])
    return np.unique(idx)


# Packet size: rms extent in the FIXED frame of the packet (not the principal axes, which swap places when two sizes
# cross):  sigma_L = length along the direction of travel, sigma_W = width across it in the orbital plane,
# sigma_H = height out of the orbital plane.  st["sig"][:, 0/1/2] = sigma_L / sigma_W / sigma_H.
SIZE_LABELS = ("σ_L (length, along the motion)", "σ_W (width, in the orbital plane)", "σ_H (height, out of the plane)")


def stats(res, cfg):
    F, n, _ = res["pos"].shape
    active = res["r"] > CAPTURE_RADIUS
    pc = res["pos"][:, 0, :].astype(float)
    vdir = np.gradient(pc, res["times"], axis=0)
    vdir /= np.linalg.norm(vdir, axis=1, keepdims=True) + 1e-12
    sig = np.zeros((F, 3))
    sig_long = np.zeros(F)
    for j in range(F):
        p = res["pos"][j][active[j]].astype(float)
        if len(p) > 10:
            d = p - p.mean(0)
            e_L, e_W, e_H = packet_axes(pc[j], vdir[j])
            sig[j] = [(d @ e_L).std(), (d @ e_W).std(), (d @ e_H).std()]      # sigma_L, sigma_W, sigma_H
            sig_long[j] = sig[j][0]
    f_ref = 1.0 if cfg.get("r_ref") is None else 1.0 - 2.0 / cfg["r_ref"]   # nu_loc / nu at the reference point
    nu_c = np.sqrt(f_ref / np.clip(1 - 2.0 / res["r"][:, 0].astype(float), 1e-6, None))
    return dict(active=active, vdir=vdir, sig=sig, sig_long=sig_long,
                frac_captured=1 - active.mean(axis=1), nu_c=nu_c, r_c=res["r"][:, 0])


# =============================================================================
# Drawing helpers
# =============================================================================
def _dark_axes(ax):
    ax.set_facecolor("black")
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0, 0, 0, 1))
        a._axinfo["grid"]["color"] = (1, 1, 1, 0.12)
        a.line.set_color((1, 1, 1, 0.5))
        a.set_tick_params(colors="white", labelsize=6)
    ax.tick_params(colors="white")


def draw_bh(ax, alpha=1.0):
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(2 * np.cos(u) * np.sin(v), 2 * np.sin(u) * np.sin(v), 2 * np.cos(v),
                    color="#161616", shade=False, alpha=alpha, linewidth=0, zorder=1)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(2 * np.cos(t), 2 * np.sin(t), 0 * t, color="#66ccff", lw=1.2)
    for R, col in ((3.0, "#ffaa33"),):
        ax.plot(R * np.cos(t), R * np.sin(t), 0 * t, color=col, lw=0.8, alpha=0.7, ls="--")
        ax.plot(R * np.cos(t), 0 * t, R * np.sin(t), color=col, lw=0.5, alpha=0.35, ls="--")


def ellipsoid(ax, c, cov, color="white", alpha=0.35):
    w, V = np.linalg.eigh(cov)
    u, v = np.mgrid[0:2 * np.pi:16j, 0:np.pi:9j]
    sph = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], axis=-1)
    pts = c + (sph * np.sqrt(np.clip(w, 0, None))) @ V.T
    ax.plot_wireframe(pts[..., 0], pts[..., 1], pts[..., 2], color=color, alpha=alpha, lw=0.4)


def equal_limits(ax, c, W):
    ax.set_xlim(c[0] - W, c[0] + W)
    ax.set_ylim(c[1] - W, c[1] + W)
    ax.set_zlim(c[2] - W, c[2] + W)
    ax.set_box_aspect((1, 1, 1))


def cloud_colours(res, cfg, j, paper=False):
    win = colour_window(cfg) if paper else None
    if win is not None:
        # narrow spectrum, stretched colours: colour = the photon's EMITTED wavelength.  The local (static-observer)
        # shift, ~5 % at the periapsis, is far larger than such a spectrum and would paint whole packets one colour;
        # it is printed as nu_loc / nu_emit on the snapshots instead.
        return display_rgb(res["lam"], win)
    r = res["r"][j].astype(float)
    return wavelength_to_rgb(local_wavelength(res["lam"], r, cfg["gain"], cfg.get("r_ref")))


# =============================================================================
# Figures
# =============================================================================
def _topdown(ax, res, st, snaps, cfg, colour_of, rings, label_r=None):
    """Orbital-plane (x-y) projection of the packet at the numbered snapshots."""
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    ax.set_facecolor("black")
    for R, kw in rings:
        ax.add_patch(plt.Circle((0, 0), R, **kw))
    ax.plot(pc_valid[:, 0], pc_valid[:, 1], color="white", lw=0.9, alpha=0.6)
    vis = cfg.get("vis_scale", 1.0)
    rng = np.random.default_rng(1)
    allp = []
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(1200, len(idx)), replace=False)
        P = res["pos"][j][idx].astype(float)
        Pd = pc[j][None, :] + (P - pc[j][None, :]) * vis          # display-only: offset from centre magnified
        ax.scatter(Pd[:, 0], Pd[:, 1], c=colour_of(j)[idx], s=3, alpha=0.7, rasterized=True)
        allp.append(P[:, :2])                                     # axis limits set from the REAL positions
        ax.text(pc[j, 0], pc[j, 1] + 2.2, str(k + 1), color="white", fontsize=12, fontweight="bold", ha="center")
    allp = np.vstack(allp + [pc_valid[:, :2]])
    lim = np.percentile(np.abs(allp), 99.5) * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.tick_params(colors="white", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#888888")
    ax.set_xlabel("x / M", color="white"); ax.set_ylabel("y / M", color="white")
    ax.grid(alpha=0.12)


def fig_overview(res, st, snaps, cfg, out):
    fig = plt.figure(figsize=(17, 8.6), facecolor="black")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.03, left=0.0, right=0.98, top=0.90, bottom=0.05)
    ax = fig.add_subplot(gs[0], projection="3d")
    _dark_axes(ax)
    draw_bh(ax)
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    col_c = wavelength_to_rgb(local_wavelength(cfg["lam0"], res["r"][valid, 0], cfg["gain"], cfg.get("r_ref")))
    vis = cfg.get("vis_scale", 1.0)
    ax.plot(*pc_valid.T, color="white", lw=0.7, alpha=0.5)
    ax.scatter(*pc_valid[::3].T, c=col_c[::3], s=6, alpha=0.95, depthshade=False)      # central geodesic, local colour
    rng = np.random.default_rng(0)
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(350, len(idx)), replace=False)
        Pd = pc[j][None, :] + (res["pos"][j][idx].astype(float) - pc[j][None, :]) * vis    # display-only
        ax.scatter(*Pd.T, c=cloud_colours(res, cfg, j)[idx], s=2.5, alpha=0.6, depthshade=False,
                   rasterized=True)
        ax.text(*(pc[j] + np.array([0, 0, 3.0])), f"{k + 1}", color="white", fontsize=12,
                fontweight="bold", ha="center")
    R = cfg["r_start"] * 1.05
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(-R * 0.6, R * 0.6)
    ax.set_box_aspect((1, 1, 0.6)); ax.view_init(*VIEW)
    ax.set_xlabel("x / M", color="white"); ax.set_ylabel("y / M", color="white"); ax.set_zlabel("z / M", color="white")
    vis_note = f"  (cloud \u00d7{vis:.2g} actual size for visibility)" if vis > 1.0 + 1e-9 else ""
    ax.set_title("3D scene" + vis_note, color="white", fontsize=11)

    ax2 = fig.add_subplot(gs[1])
    _topdown(ax2, res, st, snaps, cfg, lambda j: cloud_colours(res, cfg, j),
             rings=[(2.0, dict(color="#161616", zorder=1)),
                    (2.0, dict(fill=False, ec="#66ccff", lw=1.3, zorder=2)),
                    (3.0, dict(fill=False, ec="#ffaa33", lw=0.9, ls="--", zorder=2))])
    ax2.set_title("orbital-plane view (z = 0 projection): deflection of the packet" + vis_note, color="white", fontsize=11)
    fig.suptitle("Schwarzschild wavepacket (null-geodesic ensemble) at the numbered snapshots along the central geodesic\n"
                 "colour = wavelength measured by a static observer at that radius   "
                 "(black disc/cyan ring: horizon r = 2M, dashed: photon sphere r = 3M)", color="white", fontsize=12)
    stamp(fig, cfg)
    _save_dark(fig, out, 150)
    plt.close(fig)
    print("Saved", out)


def fig_overview_timeseries(res, st, snaps, cfg, out):
    """Combined figure: the overview scene (3D scene + orbital-plane view) on top, the single-panel time series
    (packet dimensions vs time) on the bottom. Used instead of separate fig_overview/fig_timeseries files when
    COMBINE_OVERVIEW_TIMESERIES (or --combine) is on. Content of each panel is identical to the separate figures."""
    t = res["times"]
    fig = plt.figure(figsize=(17, 13.6), facecolor="black")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1.55, 1], wspace=0.03, hspace=0.28,
                          left=0.05, right=0.98, top=0.92, bottom=0.06)

    ax = fig.add_subplot(gs[0, 0], projection="3d")
    _dark_axes(ax)
    draw_bh(ax)
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    col_c = wavelength_to_rgb(local_wavelength(cfg["lam0"], res["r"][valid, 0], cfg["gain"], cfg.get("r_ref")))
    vis = cfg.get("vis_scale", 1.0)
    ax.plot(*pc_valid.T, color="white", lw=0.7, alpha=0.5)
    ax.scatter(*pc_valid[::3].T, c=col_c[::3], s=6, alpha=0.95, depthshade=False)      # central geodesic, local colour
    rng = np.random.default_rng(0)
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(350, len(idx)), replace=False)
        Pd = pc[j][None, :] + (res["pos"][j][idx].astype(float) - pc[j][None, :]) * vis    # display-only
        ax.scatter(*Pd.T, c=cloud_colours(res, cfg, j)[idx], s=2.5, alpha=0.6, depthshade=False,
                   rasterized=True)
        ax.text(*(pc[j] + np.array([0, 0, 3.0])), f"{k + 1}", color="white", fontsize=12,
                fontweight="bold", ha="center")
    R = cfg["r_start"] * 1.05
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(-R * 0.6, R * 0.6)
    ax.set_box_aspect((1, 1, 0.6)); ax.view_init(*VIEW)
    ax.set_xlabel("x / M", color="white"); ax.set_ylabel("y / M", color="white"); ax.set_zlabel("z / M", color="white")
    vis_note = f"  (cloud \u00d7{vis:.2g} actual size for visibility)" if vis > 1.0 + 1e-9 else ""
    ax.set_title("3D scene" + vis_note, color="white", fontsize=11)

    ax2 = fig.add_subplot(gs[0, 1])
    _topdown(ax2, res, st, snaps, cfg, lambda j: cloud_colours(res, cfg, j),
             rings=[(2.0, dict(color="#161616", zorder=1)),
                    (2.0, dict(fill=False, ec="#66ccff", lw=1.3, zorder=2)),
                    (3.0, dict(fill=False, ec="#ffaa33", lw=0.9, ls="--", zorder=2))])
    ax2.set_title("orbital-plane view (z = 0 projection): deflection of the packet" + vis_note, color="white", fontsize=11)

    a = fig.add_subplot(gs[1, :])
    a.set_facecolor("black"); a.tick_params(colors="white")
    for s in a.spines.values():
        s.set_color("white")
    a.grid(alpha=0.15)
    for k, j in enumerate(snaps):
        a.axvline(t[j], color="white", ls=":", lw=0.6, alpha=0.5)
    for i, (lab, c) in enumerate(zip(SIZE_LABELS, ("#ff6666", "#66ff99", "#66aaff"))):
        a.plot(t, st["sig"][:, i], color=c, label=lab, lw=1.6)
    a.set_ylabel("packet size [M]", color="white")
    a.set_title("Packet dimensions: stretching / shearing by tidal lensing", color="white", fontsize=10)
    leg = a.legend(facecolor="black", edgecolor="white", fontsize=8)
    for tx in leg.get_texts():
        tx.set_color("white")
    a.set_xlabel("coordinate time t [M]", color="white")

    fig.suptitle("Schwarzschild wavepacket (null-geodesic ensemble) at the numbered snapshots along the central geodesic\n"
                 "colour = wavelength measured by a static observer at that radius   "
                 "(black disc/cyan ring: horizon r = 2M, dashed: photon sphere r = 3M)", color="white", fontsize=12)
    stamp(fig, cfg)
    _save_dark(fig, out, 150)
    plt.close(fig)
    print("Saved", out)


def fig_snapshots(res, st, snaps, cfg, out):
    K = len(snaps)
    ncol = 4 if K > 4 else K
    nrow = int(np.ceil(K / ncol))
    fig = plt.figure(figsize=(4.6 * ncol, 5.4 * nrow + 0.6), facecolor="black")
    pc = res["pos"][:, 0, :].astype(float)
    vis = cfg.get("vis_scale", 1.0)

    def window(j):                       # per-panel zoom: 1.3 x the 98th-percentile extent of the DISPLAYED cloud
        p = (res["pos"][j][st["active"][j]].astype(float) - pc[j]) * vis
        return max(1.3 * np.percentile(np.linalg.norm(p, axis=1), 98), 1.5) if len(p) else 2.0

    for k, j in enumerate(snaps):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection="3d")
        _dark_axes(ax)
        a = st["active"][j]
        p = (res["pos"][j][a].astype(float) - pc[j]) * vis          # display-only magnification
        ax.scatter(*p.T, c=cloud_colours(res, cfg, j)[a], s=5, alpha=0.75, depthshade=True)
        if a.sum() > 10:
            ellipsoid(ax, p.mean(0), np.cov(p.T))
        ax.scatter([0], [0], [0], color="white", s=14, marker="+", zorder=5)     # central photon
        to_bh = -pc[j] / (np.linalg.norm(pc[j]) + 1e-12)
        W = window(j)
        ax.quiver(0, 0, 0, *(to_bh * 0.75 * W), color="#66ccff", arrow_length_ratio=0.15, lw=1.6)
        ax.quiver(0, 0, 0, *(st["vdir"][j] * 0.75 * W), color="#ffdd55", arrow_length_ratio=0.15, lw=1.6)
        equal_limits(ax, np.zeros(3), W)
        ax.view_init(*VIEW)
        dn = st["nu_c"][min(j + 1, len(st["nu_c"]) - 1)] - st["nu_c"][max(j - 1, 0)]
        trend = "blueshifting ↑" if dn > 1e-4 else ("redshifting ↓" if dn < -1e-4 else "")
        box_note = f"  (\u00d7{vis:.2g} actual size)" if vis > 1.0 + 1e-9 else ""
        ax.set_title(f"({k + 1})  t = {res['times'][j]:.0f} M,  r = {st['r_c'][j]:.1f} M\n"
                     f"ν_loc/{'ν_emit' if cfg.get('r_ref') else 'ν∞'} = {st['nu_c'][j]:.3f}  {trend}\n"
                     f"σ_L, σ_W, σ_H = {st['sig'][j][0]:.2f}, {st['sig'][j][1]:.2f}, {st['sig'][j][2]:.2f} M"
                     f"   absorbed {100 * st['frac_captured'][j]:.0f}%\n"
                     f"box = ±{W:.1f} M{box_note}",
                     color="#ffdd55" if "blue" in trend else ("#ff8866" if "red" in trend else "white"),
                     fontsize=8.5)
    fig.suptitle("Packet shape and contents along the central geodesic (each panel zoomed on the central photon)\n"
                 "blue arrow → black hole,  yellow arrow → direction of travel,  "
                 "wireframe = 1σ covariance ellipsoid,  colour = locally measured wavelength"
                 + (f"   (cloud shape \u00d7{vis:.2g} actual size \u2014 real \u03c3 given per panel above)"
                    if vis > 1.0 + 1e-9 else ""),
                 color="white", fontsize=11)
    _colour_strip(fig, cfg)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.08, wspace=0.0, hspace=0.26)
    stamp(fig, cfg)
    _save_dark(fig, out, 160)
    plt.close(fig)
    print("Saved", out)


def _colour_strip(fig, cfg):
    ax = fig.add_axes([0.3, 0.03, 0.4, 0.018])
    wl = np.linspace(300, 800, 300)
    ax.imshow(wavelength_to_rgb(wl)[None], aspect="auto", extent=(300, 800, 0, 1))
    ax.set_yticks([]); ax.tick_params(colors="white", labelsize=7)
    ax.set_xlabel("locally measured wavelength (nm)", color="white", fontsize=8, labelpad=1)
    for s in ax.spines.values():
        s.set_color("white")


def fig_timeseries(res, st, snaps, cfg, out):
    t = res["times"]
    fig, a = plt.subplots(1, 1, figsize=(10, 4.5), facecolor="black")
    a.set_facecolor("black"); a.tick_params(colors="white")
    for s in a.spines.values():
        s.set_color("white")
    a.grid(alpha=0.15)
    for k, j in enumerate(snaps):
        a.axvline(t[j], color="white", ls=":", lw=0.6, alpha=0.5)

    for i, (lab, c) in enumerate(zip(SIZE_LABELS, ("#ff6666", "#66ff99", "#66aaff"))):
        a.plot(t, st["sig"][:, i], color=c, label=lab, lw=1.6)
    a.set_ylabel("packet size [M]", color="white")
    a.set_title("Packet dimensions: stretching / shearing by tidal lensing", color="white", fontsize=10)
    leg = a.legend(facecolor="black", edgecolor="white", fontsize=8)
    for tx in leg.get_texts():
        tx.set_color("white")
    a.set_xlabel("coordinate time t [M]", color="white")

    fig.tight_layout()
    stamp(fig, cfg)
    _save_dark(fig, out, 150)
    plt.close(fig)
    print("Saved", out)


def _style2d(ax):
    ax.set_facecolor("black")
    ax.tick_params(colors="white", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#888888")
    ax.grid(alpha=0.12)


def packet_axes(pc_j, vdir_j):
    """Orthonormal frame of the packet: along the motion, in-plane across, orbit normal."""
    e_par = vdir_j
    nrm = np.cross(pc_j, e_par)
    nn = np.linalg.norm(nrm)
    e_2 = nrm / nn if nn > 1e-9 else np.array([0.0, 0.0, 1.0])
    return e_par, np.cross(e_2, e_par), e_2


def gif_windows(res, st, pc, vis=1.0):
    """Zoom half-width of the packet panels per frame (98th percentile extent, lightly smoothed).
    `vis` is the display-only magnification (see VIS_SCALE): applied to the offsets BEFORE the percentile/floor
    so the returned window always matches what is actually drawn."""
    F = len(res["times"])
    W = np.ones(F)
    for j in range(F):
        a = st["active"][j]
        if a.sum() > 5:
            p = (res["pos"][j][a].astype(float) - pc[j]) * vis
            W[j] = max(1.2 * np.percentile(np.linalg.norm(p, axis=1), 98), 1.0)
    k = 7
    return np.convolve(np.pad(W, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def make_gif(res, st, cfg, out, every=1, dpi=70):
    """
    Animation, four panels:  orbital-plane overview (yellow box = zoom window) | 3D zoom co-moving with the packet
    | packet shape along/across the motion | gravitational shift of the central photon.
    Sizes are in M; the title line converts them to physical units (BH_SIZE_UM).
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    M = cfg["M_um"]
    t = res["times"]
    fig = plt.figure(figsize=(12.4, 9.4), facecolor="black")
    axA, axB = fig.add_subplot(221), fig.add_subplot(222, projection="3d")
    axC, axD = fig.add_subplot(223), fig.add_subplot(224)
    pc = res["pos"][:, 0, :].astype(float)
    vis = cfg.get("vis_scale", 1.0)
    vis_note = f" \u2014 cloud \u00d7{vis:.2g} actual size for visibility" if vis > 1.0 + 1e-9 else ""
    Wt = gif_windows(res, st, pc, vis)
    num_valid = np.sum(res["times"] <= res["T_snap_max"])         # animate only the interesting (near-hole) window
    pts = np.vstack([res["pos"][j][st["active"][j]][::4, :2] for j in range(0, num_valid, 6)])
    R = max(cfg["r_start"] * 1.05, np.percentile(np.abs(pts), 99.5) * 1.1)
    frames = list(range(0, num_valid, max(1, every)))
    if frames[-1] != num_valid - 1:
        frames.append(num_valid - 1)
    ttl = fig.suptitle("", color="white", fontsize=11)
    stamp(fig, cfg)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.06, wspace=0.16, hspace=0.24)

    def update(fi):
        j = frames[fi]
        a = st["active"][j]
        W = Wt[j]                                                  # already the DISPLAY window (vis applied inside)
        cols = cloud_colours(res, cfg, j)[a]
        P3 = res["pos"][j][a].astype(float)
        e_par, e_1, e_2 = packet_axes(pc[j], st["vdir"][j])
        rel = P3 - pc[j]                                           # REAL offsets: used for the physical sigma below
        xi_par, xi_1, xi_2 = rel @ e_par, rel @ e_1, rel @ e_2
        rel_d = rel * vis                                          # DISPLAY-ONLY offsets: used for the shape panels
        xi_par_d, xi_1_d, _ = rel_d @ e_par, rel_d @ e_1, rel_d @ e_2

        axA.cla(); _style2d(axA)
        axA.add_patch(plt.Circle((0, 0), 2.0, color="#161616", zorder=1))
        axA.add_patch(plt.Circle((0, 0), 2.0, fill=False, ec="#66ccff", lw=1.2, zorder=2))
        axA.add_patch(plt.Circle((0, 0), 3.0, fill=False, ec="#ffaa33", lw=0.9, ls="--", zorder=2))
        axA.plot(pc[:j + 1, 0], pc[:j + 1, 1], color="white", lw=0.8, alpha=0.6)
        P3d = pc[j][None, :] + rel_d
        axA.scatter(P3d[:, 0], P3d[:, 1], c=cols, s=2.5, alpha=0.75, rasterized=True)
        axA.add_patch(plt.Rectangle((pc[j, 0] - W, pc[j, 1] - W), 2 * W, 2 * W, fill=False, ec="#ffdd55", lw=0.8))
        axA.set_xlim(-R, R); axA.set_ylim(-R, R); axA.set_aspect("equal")
        axA.set_xlabel("x / M", color="white", fontsize=8); axA.set_ylabel("y / M", color="white", fontsize=8)
        axA.set_title(f"orbital plane (black disc = horizon, dashed = photon sphere){vis_note}", color="white", fontsize=9)

        axB.cla(); _dark_axes(axB)
        axB.scatter(*rel_d.T, c=cols, s=5, alpha=0.8, rasterized=True)
        axB.scatter([0], [0], [0], c="white", s=30, marker="*")
        equal_limits(axB, np.zeros(3), W); axB.view_init(*VIEW)
        axB.set_title(f"packet, co-moving zoom  (box \u00b1{W:.2g} M{', display only' if vis > 1.0 + 1e-9 else ''})",
                     color="white", fontsize=9)

        axC.cla(); _style2d(axC)
        axC.scatter(xi_par_d, xi_1_d, c=cols, s=3, alpha=0.75, rasterized=True)
        axC.axhline(0, color="white", lw=0.4, alpha=0.4); axC.axvline(0, color="white", lw=0.4, alpha=0.4)
        axC.set_xlim(-W, W); axC.set_ylim(-W, W); axC.set_aspect("equal")
        axC.set_xlabel("along the motion  [M]", color="white", fontsize=8)
        axC.set_ylabel("across (in the orbital plane)  [M]", color="white", fontsize=8)
        axC.set_title("packet shape in its own frame" + (f"  (\u00d7{vis:.2g} actual size)" if vis > 1.0 + 1e-9 else ""),
                     color="white", fontsize=9)

        axD.cla(); _style2d(axD)
        axD.plot(t, st["nu_c"], color="white", lw=1.0, alpha=0.7)
        axD.axhline(1, color="white", lw=0.5, alpha=0.5)
        axD.scatter([t[j]], [st["nu_c"][j]], s=70, zorder=3, edgecolor="white",
                    c=[wavelength_to_rgb(local_wavelength(cfg["lam0"], res["r"][j, 0], cfg["gain"], cfg.get("r_ref")))])
        axD.set_xlabel("coordinate time  [M]", color="white", fontsize=8)
        axD.set_ylabel(r"$\nu_{loc}/\nu_{emit}$ of the central photon" if cfg.get("r_ref") else
                       r"$\nu_{loc}/\nu_\infty$ of the central photon", color="white", fontsize=8)
        axD.set_title("gravitational blue/red shift along the geodesic", color="white", fontsize=9)

        s_par = xi_par.std() if len(xi_par) > 3 else 0.0            # REAL (unmagnified) rms sizes for the readout
        s1 = xi_1.std() if len(xi_1) > 3 else 0.0
        s2 = xi_2.std() if len(xi_2) > 3 else 0.0
        ttl.set_text(f"t = {t[j]:.1f} M/c = {fmt_time(t[j], M)}   |   central photon at r = {st['r_c'][j]:.1f} M "
                     f"= {fmt_len(st['r_c'][j] * M)}   |   absorbed {100 * st['frac_captured'][j]:.0f} %\n"
                     f"packet \u03c3_L, \u03c3_W, \u03c3_H = {fmt_len(s_par * M)}, {fmt_len(s1 * M)}, {fmt_len(s2 * M)}"
                     f"   (initial: {fmt_len(cfg['packet_length_um'])}, {fmt_len(cfg['packet_width_um'])})")

    FuncAnimation(fig, update, frames=len(frames)).save(out, writer=PillowWriter(fps=15), dpi=dpi)
    plt.close(fig)
    print("Saved", out, f"({len(frames)} frames)")


# =============================================================================
# Paper figures (PAPER_STYLE = True): white, drawn at their PRINTED size, saved as PNG + PDF
# =============================================================================
from matplotlib import patheffects as _pe
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

_P_ORANGE, _P_BLUE, _P_GOLD = "#e07b00", "#1f77b4", "#c99700"
_P_SIG_COLOURS = ("#d62728", "#2ca02c", "#1f77b4", "#e07b00")
_P_SIZE_LABELS = (r"$\sigma_L$ (length)", r"$\sigma_W$ (width, in plane)", r"$\sigma_H$ (height, out of plane)")


def _paper_rc():
    F = float(PAPER_FONT_PT)
    return {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
            "font.size": F, "axes.labelsize": F, "axes.titlesize": F, "xtick.labelsize": F - 1,
            "ytick.labelsize": F - 1, "legend.fontsize": F - 1, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
            "axes.labelpad": 2.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
            "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
            "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "ps.fonttype": 42}


def _save_paper(fig, out, dpi=400):
    """PNG and PDF (vector text and lines, point clouds rasterised) at the figure's exact printed size."""
    base = os.path.splitext(out)[0]
    fig.savefig(base + ".png", dpi=dpi)
    fig.savefig(base + ".pdf", dpi=dpi)
    plt.close(fig)
    print("Saved", base + ".png", "and", base + ".pdf")


def _save_dark(fig, out, dpi):
    """The previous dark figures: PNG as before, plus the same figure as PDF."""
    fig.savefig(out, dpi=dpi, facecolor="black")
    fig.savefig(os.path.splitext(out)[0] + ".pdf", dpi=dpi, facecolor="black")


def _times_sci(x):
    """Display magnification as text: x1.2, x8.4 10^9 ..."""
    if x < 1e3:
        return rf"$\times{x:.2g}$"
    e = int(np.floor(np.log10(x)))
    return rf"$\times{x / 10 ** e:.2g}\times10^{{{e}}}$"


def _fmt3(vals_um):
    """Three lengths in micrometres with one shared SI unit: '3.75, 1.50, 1.50 um'."""
    big = max(abs(v) for v in vals_um) or 1.0
    for unit, f in (("km", 1e9), ("m", 1e6), ("mm", 1e3), ("µm", 1.0), ("nm", 1e-3), ("pm", 1e-6)):
        if big >= f:
            dec = 2 if big / f < 10 else (1 if big / f < 100 else 0)
            return ", ".join(f"{v / f:.{dec}f}" for v in vals_um) + f" {unit}"
    return ", ".join(f"{v:.2g}" for v in vals_um) + " µm"


def _p_halo(txt):
    txt.set_path_effects([_pe.withStroke(linewidth=2.2, foreground="white")])
    return txt


def _p_style3d(ax, ticks=True):
    ax.set_facecolor("white")
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.965, 0.965, 0.965, 1.0))
        a._axinfo["grid"]["color"] = (0, 0, 0, 0.09)
        a._axinfo["grid"]["linewidth"] = 0.4
        a.line.set_color((0, 0, 0, 0.55))
        a.line.set_linewidth(0.6)
        if ticks:
            a.set_tick_params(labelsize=PAPER_FONT_PT - 2, pad=-1)
        else:
            a.set_ticklabels([])
            a.set_ticks([])


def _p_wl_colorbar(fig, cax, lo, hi, label, orientation="vertical"):
    wl = np.linspace(lo, hi, 256)
    sm = ScalarMappable(norm=Normalize(lo, hi), cmap=ListedColormap(wavelength_to_rgb(wl)))
    cb = fig.colorbar(sm, cax=cax, orientation=orientation)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=PAPER_FONT_PT - 1.5, width=0.5, length=2)
    cb.set_label(label, fontsize=PAPER_FONT_PT - 0.5, labelpad=2)
    return cb


def _p_wl_colorbar_stretched(fig, cax, win, label, orientation="vertical"):
    """Colour bar of STRETCHED colours: the colours as drawn next to the true colours of the same wavelengths, ticks
    in real nm -- so a reader sees that e.g. violet here is really ~green."""
    from matplotlib.ticker import ScalarFormatter, MaxNLocator
    F = PAPER_FONT_PT
    lo, hi = win
    wl = np.linspace(lo, hi, 256)
    shown, true = display_rgb(wl, win), wavelength_to_rgb(wl)
    fmt = ScalarFormatter(useOffset=False)
    if orientation == "vertical":
        cax.imshow(np.stack([shown, true], axis=1), origin="lower", aspect="auto", extent=(0, 2, lo, hi),
                   interpolation="nearest")
        cax.axvline(1.0, color="white", lw=0.6)
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.yaxis.set_major_locator(MaxNLocator(5))
        cax.yaxis.set_major_formatter(fmt)
        cax.set_ylabel(label + "\nleft: as drawn (stretched), right: true colour", fontsize=F - 1,
                       labelpad=2)
    else:
        cax.imshow(np.stack([true, shown], axis=0), origin="lower", aspect="auto", extent=(lo, hi, 0, 2),
                   interpolation="nearest")
        cax.axhline(1.0, color="white", lw=0.6)
        cax.set_yticks([0.5, 1.5])
        cax.set_yticklabels(["true", "drawn"])
        cax.xaxis.set_major_locator(MaxNLocator(5))
        cax.xaxis.set_major_formatter(fmt)
        cax.set_xlabel(label + ", colours stretched for visibility", fontsize=F - 0.5, labelpad=1)
    cax.tick_params(labelsize=F - 1.5, width=0.5, length=2, pad=1)
    for sp in cax.spines.values():
        sp.set_linewidth(0.5)
    return cax


# ---- engine-specific pieces (GR) ----------------------------------------------------------------------------
_P_WL_RANGE = (300.0, 800.0)
_P_WL_LABEL = r"local wavelength $\lambda_{\rm loc}$ (nm)"


def _p_wl_bar(fig, cax, cfg, orientation="vertical"):
    win = colour_window(cfg)
    if win is None:
        return _p_wl_colorbar(fig, cax, *_P_WL_RANGE, _P_WL_LABEL, orientation=orientation)
    return _p_wl_colorbar_stretched(fig, cax, win, r"emitted wavelength $\lambda$ (nm)", orientation)


def _p_hole3d(ax):
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(2 * np.cos(u) * np.sin(v), 2 * np.sin(u) * np.sin(v), 2 * np.cos(v), color="#111111",
                    shade=False, linewidth=0, zorder=1)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(3.0 * np.cos(t), 3.0 * np.sin(t), 0 * t, color=_P_ORANGE, lw=0.7, ls="--")


def _p_hole2d(ax):
    ax.add_patch(plt.Circle((0, 0), 2.0, color="#111111", zorder=3))
    ax.add_patch(plt.Circle((0, 0), 3.0, fill=False, ec=_P_ORANGE, lw=0.7, ls="--", zorder=3))


def _p_colour_of(res, cfg):
    return lambda j: cloud_colours(res, cfg, j, paper=True)


# ---- shared panels ------------------------------------------------------------------------------------------
def _p_scene(ax3, ax2, res, st, snaps, cfg, colour_of):
    """(a) 3-D scene and (b) orbital plane seen from above, packets at the numbered snapshots."""
    F = PAPER_FONT_PT
    pc = res["pos"][:, 0, :].astype(float)
    pcv = pc[res["times"] <= res["T_snap_max"]]
    vis = cfg.get("vis_scale", 1.0)
    rng = np.random.default_rng(0)
    clouds = []
    for j in snaps:
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(500, len(idx)), replace=False)
        clouds.append((j, idx, pc[j][None, :] + (res["pos"][j][idx].astype(float) - pc[j][None, :]) * vis))
    # orbital-plane limits: the path (and the drawn clouds), with the hole, cropped tightly
    allxy = np.vstack([pcv[:, :2]] + [P[:, :2] for _, _, P in clouds] + [np.array([[0.0, 0.0]])])
    x0, x1 = allxy[:, 0].min(), allxy[:, 0].max()
    y0, y1 = allxy[:, 1].min(), allxy[:, 1].max()
    pad = 0.06 * (x1 - x0)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    ym = 0.5 * (y0 + y1)
    hy = max(0.5 * (y1 - y0), 0.28 * (x1 - x0))           # never flatter than ~1.8 : 1
    y0, y1 = ym - hy, ym + hy

    # (a) 3-D
    _p_style3d(ax3)
    _p_hole3d(ax3)
    ax3.plot(*pcv.T, color="0.35", lw=0.7)
    R = cfg["r_start"] * 1.05
    for k, (j, idx, P) in enumerate(clouds):
        ax3.scatter(*P.T, c=colour_of(j)[idx], s=0.8, alpha=0.75, depthshade=False, linewidths=0, rasterized=True)
        _p_halo(ax3.text(*(pc[j] + np.array([0, 0, 0.09 * (x1 - x0)])), str(k + 1), fontsize=F - 0.5, fontweight="bold",
                         ha="center", va="bottom"))
    hz = 0.22 * (x1 - x0)
    ax3.set_xlim(x0, x1); ax3.set_ylim(y0, y1); ax3.set_zlim(-hz, hz)
    try:
        ax3.set_box_aspect((x1 - x0, y1 - y0, 2 * hz), zoom=1.18)
    except TypeError:
        ax3.set_box_aspect((x1 - x0, y1 - y0, 2 * hz))
    ax3.view_init(*VIEW)
    ax3.set_xlabel(r"$x/M$", labelpad=-4, fontsize=F - 0.5)
    ax3.set_ylabel(r"$y/M$", labelpad=-4, fontsize=F - 0.5)
    from matplotlib.ticker import MaxNLocator
    ax3.yaxis.set_major_locator(MaxNLocator(3))
    ax3.zaxis.set_ticks([])                       # the scene is thin in z: no z scale (it would hit panel (b))
    ax3.zaxis.line.set_alpha(0.0)

    # (b) orbital plane from above
    _p_hole2d(ax2)
    ax2.plot(pcv[:, 0], pcv[:, 1], color="0.35", lw=0.7, zorder=2)
    for k, (j, idx, P) in enumerate(clouds):
        ax2.scatter(P[:, 0], P[:, 1], c=colour_of(j)[idx], s=1.0, alpha=0.75, linewidths=0, rasterized=True,
                    zorder=4)
        top = P[:, 1].max()
        _p_halo(ax2.text(pc[j, 0], top + 0.04 * (y1 - y0), str(k + 1), fontsize=F - 0.5, fontweight="bold",
                         ha="center", va="bottom", zorder=5))
    ax2.set_xlim(x0, x1); ax2.set_ylim(y0, y1); ax2.set_aspect("equal")
    ax2.set_xlabel(r"$x/M$"); ax2.set_ylabel(r"$y/M$")
    ax2.grid(alpha=0.25, lw=0.4)
    if vis > 1.0 + 1e-9:
        ax2.text(0.015, 0.03, "packets drawn " + _times_sci(vis), transform=ax2.transAxes, fontsize=F - 1.5,
                 ha="left", va="bottom", color="0.25")


def _p_sizes(a, res, st, snaps, cfg, with_long):
    """Packet size (sigma_L, sigma_W, sigma_H in the packet's own frame, physical units) against time."""
    F = PAPER_FONT_PT
    t = res["times"]
    M = cfg["M_um"]
    y = st["sig"] * M                                    # [um]
    unit, f_u = (("mm", 1e-3) if np.nanmax(y) >= 1e3 else (r"$\mu$m", 1.0))
    log = cfg.get("size_axis", SIZE_AXIS) == "log"
    for i in range(3):
        a.plot(t, y[:, i] * f_u, color=_P_SIG_COLOURS[i], lw=1.1, label=_P_SIZE_LABELS[i])
    for k, j in enumerate(snaps):
        a.axvline(t[j], color="0.6", lw=0.5, ls=":", zorder=0)
        a.text(t[j], 1.0, str(k + 1), transform=a.get_xaxis_transform(), ha="center", va="bottom",
               fontsize=F - 2, color="0.35")
    a.set_xlim(t[0], t[-1])
    if log:
        a.set_yscale("log")
        pos = y[y > 0] * f_u
        if pos.size:
            a.set_ylim(pos.min() / 1.6, pos.max() * 2.5)
    else:
        a.set_ylim(bottom=0)
    a.set_xlabel(r"coordinate time $t$ ($M/c$)" if with_long else r"time $t$ ($M/c$)")
    a.set_ylabel(f"packet size ({unit})")
    a.grid(alpha=0.25, lw=0.4)
    a.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.3)


# ---- figures --------------------------------------------------------------------------------------------------
def paper_overview(res, st, snaps, cfg, out, timeseries=False):
    """Overview for a paper: (a) 3-D scene, (b) orbital plane; with timeseries=True also (c) packet size vs time."""
    W = float(PAPER_FIG_WIDTH_IN)
    H = 2.9 + (2.2 if timeseries else 0.0)
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        top = 1.0 - 0.06 / H
        y_scene = (2.2 + 0.25) / H if timeseries else 0.13 / H
        ax3 = fig.add_axes([0.0, y_scene - 0.05 / H, 0.46, top - y_scene + 0.07 / H], projection="3d")
        w2 = 0.39 if colour_window(cfg) is None else 0.335        # room for the two-band colour bar
        ax2 = fig.add_axes([0.52, y_scene + 0.33 / H, w2, top - y_scene - 0.33 / H])
        _p_scene(ax3, ax2, res, st, snaps, cfg, _p_colour_of(res, cfg))
        # the top view is drawn with equal axes: put the colour bar right next to where it really ends
        fig.canvas.draw()
        pos = ax2.get_position()
        cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012 if colour_window(cfg) is None else 0.022, pos.height])
        _p_wl_bar(fig, cax, cfg)
        fig.text(0.01, top, "(a)", fontweight="bold", va="top")
        fig.text(pos.x0 - 0.065, pos.y1, "(b)", fontweight="bold", va="top")
        if timeseries:
            a = fig.add_axes([0.085, 0.42 / H, 0.89, 1.55 / H])
            _p_sizes(a, res, st, snaps, cfg, with_long=True)
            fig.text(0.01, (0.42 + 1.55 + 0.12) / H, "(c)", fontweight="bold", va="top")
        _save_paper(fig, out)


def paper_timeseries(res, st, snaps, cfg, out):
    W, H = float(PAPER_COL_WIDTH_IN), 2.5
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        a = fig.add_axes([0.17, 0.17, 0.79, 0.73])
        _p_sizes(a, res, st, snaps, cfg, with_long=True)
        _save_paper(fig, out)


def paper_snapshots(res, st, snaps, cfg, out):
    """The packet at every snapshot, zoomed on it (3-D, same view angle), for a paper: 2 rows of 4 (for 8)."""
    F = PAPER_FONT_PT
    K = len(snaps)
    ncol = 4 if K > 4 else K
    nrow = int(np.ceil(K / ncol))
    W = float(PAPER_FIG_WIDTH_IN)
    title_h, cell_h, foot_h = 0.50, 1.45, 0.55
    H = nrow * (title_h + cell_h) + foot_h
    M = cfg["M_um"]
    pc = res["pos"][:, 0, :].astype(float)
    vis = cfg.get("vis_scale", 1.0)
    cw = W / ncol
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        for k, j in enumerate(snaps):
            row, col = divmod(k, ncol)
            y_cell = H - (row + 1) * (title_h + cell_h)
            ax = fig.add_axes([(col * cw - 0.05) / W, y_cell / H, (cw + 0.10) / W, cell_h / H], projection="3d")
            _p_style3d(ax, ticks=False)
            a = st["active"][j]
            p = (res["pos"][j][a].astype(float) - pc[j]) * vis
            ax.scatter(*p.T, c=cloud_colours(res, cfg, j, paper=True)[a], s=1.5, alpha=0.75, depthshade=False, linewidths=0,
                       rasterized=True)
            if a.sum() > 10:
                ellipsoid(ax, p.mean(0), np.cov(p.T), color="0.25", alpha=0.45)
            ax.scatter([0], [0], [0], color="black", s=12, marker="+", linewidths=0.8)
            Wd = max(1.3 * np.percentile(np.linalg.norm(p, axis=1), 98), 1e-30) if len(p) else 1.0
            to_bh = -pc[j] / (np.linalg.norm(pc[j]) + 1e-12)
            ax.quiver(0, 0, 0, *(to_bh * 0.98 * Wd), color=_P_BLUE, arrow_length_ratio=0.16, lw=1.5)
            ax.quiver(0, 0, 0, *(st["vdir"][j] * 0.98 * Wd), color=_P_GOLD, arrow_length_ratio=0.16, lw=1.5)
            equal_limits(ax, np.zeros(3), Wd)
            try:
                ax.set_box_aspect((1, 1, 1), zoom=1.05)
            except TypeError:
                pass
            ax.view_init(*VIEW)
            # title: 3 short lines; sizes in PHYSICAL units (in M they are ~1e-10 for a real hole)
            dn = st["nu_c"][min(j + 1, len(st["nu_c"]) - 1)] - st["nu_c"][max(j - 1, 0)]
            arrow = r"$\uparrow$" if dn > 1e-4 else (r"$\downarrow$" if dn < -1e-4 else "")
            absd = 100 * st["frac_captured"][j]
            xc = (col + 0.5) * cw / W
            yt = (y_cell + cell_h + title_h - 0.04) / H
            fig.text(xc, yt, rf"({k + 1})  $t = {res['times'][j]:.0f}\,M$,  $r = {st['r_c'][j]:.1f}\,M$",
                     ha="center", va="top", fontsize=F - 0.5, fontweight="bold")
            nu_ref = r"\nu_{\rm emit}" if cfg.get("r_ref") else r"\nu_\infty"
            fig.text(xc, yt - 0.165 / H, rf"$\nu_{{\rm loc}}/{nu_ref} = {st['nu_c'][j]:.3f}$ {arrow}"
                     + (f",  absorbed {absd:.0f} %" if absd >= 0.5 else ""), ha="center", va="top", fontsize=F - 1)
            fig.text(xc, yt - 0.315 / H, r"$\sigma_{L,W,H}$ = " + _fmt3(st["sig"][j] * M), ha="center", va="top",
                     fontsize=F - 1)
            fig.text((col * cw + 0.08) / W, (y_cell + 0.04) / H, r"box $\pm$" + fmt_len(Wd / vis * M),
                     ha="left", va="bottom", fontsize=F - 2, color="0.3")
        # footer: legend of the symbols + wavelength colour bar
        handles = [Line2D([], [], color=_P_BLUE, lw=1.4), Line2D([], [], color=_P_GOLD, lw=1.4),
                   Line2D([], [], color="0.25", lw=0.8, alpha=0.7),
                   Line2D([], [], color="black", marker="+", ls="none", markersize=6)]
        labels = ["towards the hole", "direction of travel", r"1$\sigma$ ellipsoid", "central photon"]
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.06 / H), ncol=2, frameon=False,
                   fontsize=F - 1, handlelength=1.4, columnspacing=1.0, borderaxespad=0.0)
        cax = fig.add_axes([0.56, 0.30 / H, 0.40, (0.07 if colour_window(cfg) is None else 0.13) / H])
        _p_wl_bar(fig, cax, cfg, orientation="horizontal")
        _save_paper(fig, out)


def paper_captions(cfg, outdir, names):
    """Suggested caption text (what the dark figures printed as titles and footers)."""
    M = cfg["M_um"]
    vis = cfg.get("vis_scale", 1.0)
    scale = (f"M = {fmt_len(M)} (R_S = {fmt_len(2 * M)}), b = {cfg['b'] / 2.0:.2f} R_S, start radius "
             f"{cfg['r_start'] / 2.0:g} R_S, packet rms size {fmt_len(cfg['packet_length_um'])} x "
             f"{fmt_len(cfg['packet_width_um'])}, spectrum {cfg['lam0']:g} +- {cfg['lam_sigma']:g} nm"
             + (" measured at the start point" if cfg.get("r_ref") else " at infinity")
             + f". The packet is created at t = 0 at r = {cfg['r_start']:g} M (not propagated in from infinity).")
    vis_txt = (f" Next to the hole the packets are drawn x{vis:.2g} their real size (offsets from the packet centre "
               f"magnified for visibility only)." if vis > 1.0 + 1e-9 else "")
    text = {
        "overview": "Schwarzschild wavepacket (ensemble of null geodesics) at the numbered snapshots along the central "
                    "geodesic: (a) 3-D view, (b) orbital plane seen from above. Black disc: horizon r = 2M; dashed: "
                    "photon sphere r = 3M. Colour: wavelength measured by a static observer at the photon's radius."
                    + vis_txt + " " + scale,
        "timeseries": "Size of the photon cloud against coordinate time: rms length sigma_L along the direction of "
                      "travel, width sigma_W across it in the orbital plane and height sigma_H out of the orbital "
                      "plane; dotted lines: the numbered snapshots. "
                      + scale,
        "snapshots": "The packet at the numbered snapshots, each panel zoomed on the central photon (same viewing "
                     "angle as the overview; box half-width in physical units in each panel). Blue arrow: towards the "
                     "hole; gold arrow: direction of travel; grey wireframe: 1-sigma covariance ellipsoid. "
                     + ("nu_loc/nu_emit: frequency of the central photon measured by a static observer, relative to "
                        "the emission at the start point" if cfg.get("r_ref") else "nu_loc/nu_inf: frequency of the "
                        "central photon measured by a static observer, relative to infinity")
                     + " (arrow: blue- or redshifting). Colour: locally measured wavelength." + vis_txt + " " + scale,
    }
    with open(os.path.join(outdir, "paper_captions.txt"), "w") as fh:
        for key in names:
            fh.write(f"[{key}]\n{text[key]}\n\n")
    print("Saved", os.path.join(outdir, "paper_captions.txt"))


# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bh-size", type=float, default=BH_SIZE_UM, help="M = GM/c^2 as a length [um]  (R_S = 2M)")
    p.add_argument("--b-over-rs", type=float, default=B_OVER_RS, help="impact parameter / R_S (same in GR and optical runs!)")
    p.add_argument("--b", type=float, default=None, help="alternative to --b-over-rs: impact parameter in units of M (= 2 b/R_S)")
    p.add_argument("--start-over-rs", type=float, default=START_OVER_RS, help="start radius / R_S")
    p.add_argument("--emit-at-start", action=argparse.BooleanOptionalAction, default=EMIT_AT_START,
                   help="the spectrum is the one measured at the start point, frequencies relative to the emission "
                        "(default %(default)s); --no-emit-at-start: spectrum at infinity (previous convention)")
    p.add_argument("--packet-length", type=float, default=PACKET_LENGTH_UM, help="physical rms packet length [um]")
    p.add_argument("--packet-width", type=float, default=PACKET_WIDTH_UM, help="physical rms packet width [um]")
    p.add_argument("--diffraction", action="store_true",
                   help="give the rays the diffraction angle of a minimum-uncertainty packet: sigma_theta = lambda0/(4 pi sigma_perp)")
    p.add_argument("--gif-step", type=int, default=1, help="use every n-th frame in the GIF")
    p.add_argument("--gif-dpi", type=int, default=70)
    p.add_argument("--n", type=int, default=N_PHOTONS, help="number of photons")
    p.add_argument("--lam0", type=float, default=LAMBDA_CENTER)
    p.add_argument("--lam-sigma", type=float, default=LAMBDA_SIGMA)
    p.add_argument("--gain", type=float, default=SHIFT_GAIN, help="colour-shift exaggeration (1 = exact)")
    p.add_argument("--vis-scale", type=float, default=None,
                   help="display-only magnification of the packet's offset from its own centre, used ONLY in the "
                        "panels that share the hole's frame (3D scene, orbital-plane view, GIF top-left); default: "
                        "auto so the packet is visible; pass 1 to see it at its true (possibly invisible) size")
    p.add_argument("--snapshots", type=int, default=N_SNAPSHOTS)
    p.add_argument("--frames", type=int, default=N_FRAMES)
    p.add_argument("--dt", type=float, default=DT_MAX)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--gif", action="store_true", help="also render an animation (slower)")
    p.add_argument("--combine", action=argparse.BooleanOptionalAction, default=COMBINE_OVERVIEW_TIMESERIES,
                   help="draw the overview scene and the time series panel in one combined figure "
                        "(default: %(default)s); the snapshot grid is always separate. Use --no-combine to force "
                        "separate files")
    p.add_argument("--colour-stretch", choices=["auto", "on", "off"], default=COLOUR_STRETCH,
                   help="stretch the wavelength colours over the packet's spectrum (default: COLOUR_STRETCH = %(default)s)")
    p.add_argument("--size-axis", choices=["linear", "log"], default=SIZE_AXIS,
                   help="y axis of the packet-size time series (default: SIZE_AXIS = %(default)s)")
    p.add_argument("--paper", action=argparse.BooleanOptionalAction, default=PAPER_STYLE,
                   help="white, print-sized figures for a paper, PNG + PDF (default: PAPER_STYLE = %(default)s); "
                        "--no-paper gives the previous dark figures (also as PDF)")
    p.add_argument("--t-max", type=float, default=T_MAX,
                   help="actually stop the simulation at this coordinate time [M], instead of the automatic "
                        "capture/return-based length (which is extended 10x past the return point so the "
                        "far-field panels can show the relaxation back to nu_inf). Every figure (overview, "
                        "snapshots, time series, GIF) is then built from this shorter run. "
                        "Default: automatic.")
    a = p.parse_args()
    b_over_rs = a.b / 2.0 if a.b is not None else a.b_over_rs
    cfg = dict(M_um=a.bh_size, b_over_rs=b_over_rs, start_over_rs=a.start_over_rs,
               packet_length_um=a.packet_length, packet_width_um=a.packet_width, diffraction=a.diffraction,
               n=a.n, lam0=a.lam0, lam_sigma=a.lam_sigma, gain=a.gain, vis_scale=a.vis_scale,
               t_max=a.t_max, frames=a.frames, dt=a.dt, seed=a.seed, size_axis=a.size_axis,
               colour_stretch=a.colour_stretch)
    derive_geometry(cfg)
    cfg["r_ref"] = cfg["r_start"] if a.emit_at_start else None          # where LAMBDA_CENTER is measured
    os.makedirs(a.outdir, exist_ok=True)
    physical_setup(cfg, a.outdir, "GR")
    f0 = 1.0 - 2.0 / cfg["r_start"]
    yc = cfg["b"] * np.sqrt(f0)
    print(f"[setup] packet CREATED at t = 0 at r = {cfg['r_start']:g} M (x = {-np.sqrt(cfg['r_start'] ** 2 - yc ** 2):.2f}, "
          f"y = {yc:.3f} M; local direction +x, L/E = b = {cfg['b']:g} M), not propagated in from infinity; "
          + (f"spectrum {cfg['lam0']:g} +- {cfg['lam_sigma']:g} nm measured by a static observer THERE (EMIT_AT_START), "
             f"frequencies relative to the emission" if a.emit_at_start else
             f"spectrum {cfg['lam0']:g} +- {cfg['lam_sigma']:g} nm at INFINITY (EMIT_AT_START = False): at the start "
             f"it is already {cfg['lam0'] * np.sqrt(f0):.1f} nm"))
    if abs(b_over_rs) < 3 * np.sqrt(3) / 2:
        print(f"[setup] b/R_S = {abs(b_over_rs):.2f} is below the critical 3*sqrt(3)/2 = 2.598: the central photon is captured")

    res = run(cfg)
    st = stats(res, cfg)
    snaps = choose_snapshots(res, a.snapshots)
    if a.vis_scale is None and cfg["vis_scale"] > 1.0 + 1e-9:
        # automatic magnification: set from the packet at the start, then capped so the largest packet of the
        # snapshots does not swamp the scene (a dispersed packet can be many times longer than at the start)
        s_max = float(np.max(st["sig"][snaps]))
        cap = max(1.0, VIS_MAX_FRAC * cfg["r_start"] / s_max) if s_max > 0 else cfg["vis_scale"]
        if cap < cfg["vis_scale"]:
            print(f"[setup] the packet grows to {fmt_len(s_max * cfg['M_um'])} rms: the shared-frame panels draw it "
                  f"x{cap:.3g} (instead of x{cfg['vis_scale']:.3g}) so the snapshots do not overlap")
            cfg["vis_scale"] = cap
            import json
            pth = os.path.join(a.outdir, "setup.json")
            if os.path.exists(pth):
                with open(pth) as fh:
                    d_ = json.load(fh)
                d_["vis_scale"] = cap
                with open(pth, "w") as fh:
                    json.dump(d_, fh, indent=2)
    print(f"snapshot frames {list(snaps)} -> t = {np.round(res['times'][snaps], 1)} M; "
          f"absorbed at the end: {100 * st['frac_captured'][-1]:.1f} %")

    if a.paper:
        if a.combine:
            paper_overview(res, st, snaps, cfg, os.path.join(a.outdir, "gr_overview_timeseries.png"), timeseries=True)
        else:
            paper_overview(res, st, snaps, cfg, os.path.join(a.outdir, "gr_overview.png"))
            paper_timeseries(res, st, snaps, cfg, os.path.join(a.outdir, "gr_timeseries.png"))
        paper_snapshots(res, st, snaps, cfg, os.path.join(a.outdir, "gr_snapshots.png"))
        paper_captions(cfg, a.outdir, ["overview", "timeseries", "snapshots"])
    elif a.combine:
        fig_overview_timeseries(res, st, snaps, cfg, os.path.join(a.outdir, "gr_overview_timeseries.png"))
    else:
        fig_overview(res, st, snaps, cfg, os.path.join(a.outdir, "gr_overview.png"))
        fig_timeseries(res, st, snaps, cfg, os.path.join(a.outdir, "gr_timeseries.png"))
    if not a.paper:
        fig_snapshots(res, st, snaps, cfg, os.path.join(a.outdir, "gr_snapshots.png"))
    if a.gif:
        make_gif(res, st, cfg, os.path.join(a.outdir, "gr_wavepacket.gif"), every=a.gif_step, dpi=a.gif_dpi)


if __name__ == "__main__":
    main()