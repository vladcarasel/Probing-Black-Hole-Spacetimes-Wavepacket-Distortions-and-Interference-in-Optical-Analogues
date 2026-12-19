#!/usr/bin/env python3
"""
3D wavepacket in the optical black-hole analogue (continuous ray tracing, one ray per
wavelength/position), reconstructed as a 3D object at selected points of the trajectory.

Companion of  Wavepacket/code/wave_packet_2D.py  and  gr_wavepacket_3d.py.

What is reused from the repository
----------------------------------
* the optical index profile and its normalisation, through the class
  OpticalBlackHoleDispersive of wave_packet_2D.py (Schwarzschild or Kerr-Newman,
  b_inf, P0 normalisation, r_sim cut-off, Cauchy dispersion n = n_base * (A + B/lambda^2),
  lambda in nm, B in nm^2);
* the "continuous ray tracing" of that file (ray direction bent by grad(ln n) of the repository profile,
  numerical gradient evaluated for the wavelength of each ray), now in 3D, for every ray, with a 4th-order
  Runge-Kutta step in physical time (the first-order update of the 2D code made rays of different colour
  drift apart by ~0.02 M purely numerically);
* the same packet definition (Gaussian, lambda0 = 550 nm, sigma = 100 nm, 30 wavelengths, +-3 sigma).

What is new
-----------
* 3D: the packet is a cloud of N rays whose starting points form a 3D Gaussian
  (SIGMA_LONG along the direction of motion, SIGMA_PERP in both transverse directions). Each ray
  gets a wavelength drawn from the Gaussian spectrum and is traced in its own orbital plane, so the
  black hole is a sphere and the packet keeps all three space dimensions (no axis is spent on the wave).
* physical time: every ray is advanced in *time* rather than in arc length,
        ds = c dt / n_g(r, lambda),        n_g = n - lambda dn/dlambda = n_base (A + 3B/lambda^2)
  (group index; --phase uses n instead). Rays of different colour therefore lag behind each other
  (dephasing / chromatic elongation of the packet) and a snapshot is the packet at one instant.
  NOTE: with the multiplicative Cauchy factor, A + B/lambda^2 cancels in grad(ln n), so the
  SPATIAL paths of rays that start at the same place are identical for all wavelengths (as in the
  2D wavepacket code); the colours separate through their different travel times.
* reconstruction: at N_SNAPSHOTS points equally spaced along the central ray, the whole cloud is drawn
  (3D scatter, covariance ellipsoid) together with a "dephasing" diagram (position along the
  direction of travel vs wavelength).

Optical device of finite size (EDGE_OVER_RS, default 15 R_S = 30 M): outside it the packet travels in VACUUM
(n = 1, no dispersion); it is created at the start radius at t = 0, so nothing is propagated in from infinity and no
dispersion accumulates before the device.  Inside, n = q(r) G(lambda)/G0 with q = n_base(r)/n_base(R) (= 1 at the
edge), G = A + B/lambda^2, G0 = G(lambda0): continuous at the edge for lambda0.  All colours follow the ray of the
colour-free profile q (as before, the Cauchy factor does not bend rays); the colour-dependent index step where the
dispersion starts (flat entrance face, normal incidence: no refraction) and ends (exit through the sphere: |G/G0 - 1|
< 1 % over 400-700 nm, i.e. <~ 0.3 deg) is not refracted -- the colours separate through their travel times only.

3D extension of the profile: the repository index is a radial function n(r) (for Kerr-Newman it was
derived for the equatorial plane); here it is applied spherically symmetrically to all three dimensions.

Files needed in the same folder: wave_packet_2D.py, Schwarzchild.py, Kerr_Newman.py.
    python optical_wavepacket_3d.py                            # the real optical device (R_S = 5 um), packet a few um
    python optical_wavepacket_3d.py --mode kerr_newman --b-over-rs -2.5 --spin 0.5 --charge 0.3   # counter-rotating
    python optical_wavepacket_3d.py --A 1.5 --B 3e4 --gif      # 4-panel animation in physical units
    python optical_wavepacket_3d.py --bh-size 1.5e9             # same absolute scale as the GR script's default
                                                                  # real hole (1.5 km) - packet becomes invisible
    python optical_wavepacket_3d.py --vis-scale 1               # turn OFF the display exaggeration (true size)

Scaling rule (shared with gr_wavepacket_3d.py): the trajectory is set by ratios to R_S = 2M (b/R_S, start/R_S),
never by absolute lengths. The packet keeps its PHYSICAL size, so changing --bh-size changes only the size of the
packet relative to the black hole and therefore its elongation, not the n-profile region that it explores.
The run writes setup.json; the GR and optical runs must show identical b_over_RS / start_over_RS - but NOT
necessarily the same BH_SIZE_UM (see next paragraph): keep the packet's physical size (PACKET_LENGTH_UM /
PACKET_WIDTH_UM) and the ratios equal between the two scripts for a like-for-like comparison, and let each
script's BH_SIZE_UM be its own real length.
(--b is still accepted, in units of M: b/R_S = b/2.)

BH_SIZE_UM is the size of THIS device, independent of gr_wavepacket_3d.py's BH_SIZE_UM: it defaults to R_S = 5 um,
the real physical size of the built optical analogue (not a stand-in for an astrophysical hole) - so with the
default packet (a few um) the two are already comparable and the deformation is visible without any display
trick. The GR script's default is a real ~1 solar-mass hole (R_S ~ 3 km) instead, because that IS what a real
black hole is; the two defaults are deliberately different lengths for the same reason a real photon wavepacket
is deliberately the same few-um size in both scripts (it is a real, physical object, not scaled to match).
Point --bh-size at a large (e.g. astrophysical) length here too and the packet becomes correspondingly hard to
see: the panels that share the hole's frame (fig_overview, GIF top-left) then draw each ray's offset from the
packet centre magnified by VIS_SCALE (auto-computed, printed in [setup], overridable with --vis-scale) purely
for the picture; the ray tracing and every reported size always use the real, unscaled packet.
"""

import argparse
import os
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from wave_packet_2D import OpticalBlackHoleDispersive          # repository class

# =============================================================================
# PARAMETERS  (all also on the command line, see --help)
# =============================================================================
# ---- OUTPUT LAYOUT ----------------------------------------------------------------------------------
COMBINE_OVERVIEW_TIMESERIES = False   # True: draw the overview scene and the (packet-size) time series panel in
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
T_MAX = 500                          # None: automatic run length (until the central ray returns to the start
                                      #   radius or is absorbed; extended 10x past that point if it returns, so the
                                      #   far-field panels can show it relaxing back to n=1). Set to a time [M/c]
                                      #   to actually stop the integration there instead -- every figure (overview,
                                      #   snapshots, time series, GIF) is then built from that shorter run, not from
                                      #   a cropped view of the longer one.

MODE = "schwarzschild"      # "schwarzschild" or "kerr_newman"
# ---- PHYSICAL SETUP: identical block in gr_wavepacket_3d.py and optical_wavepacket_3d.py --------------
# The trajectory is fixed by DIMENSIONLESS ratios to R_S = 2M, so the GR and the optical run always explore the
# same curvature / the same n-profile region. Only the *physical size* of the black hole (and hence the size of
# the packet relative to it) changes with BH_SIZE_UM.
BH_SIZE_UM = 2.5           # M = GM/c^2 as a length [um] (R_S = 2M).  The real size of THIS optical device
                           #   (R_S = 5 um) - independent of gr_wavepacket_3d.py's BH_SIZE_UM (a real astrophysical
                           #   hole, e.g. 1.5 km). See the module docstring for why they differ on purpose.
B_OVER_RS = 8.0            # impact parameter / R_S  (b = B_OVER_RS * 2M). Keep it equal in both programs.
                           #   (sign = rotation sense for Kerr-Newman; GR critical value: 3*sqrt(3)/2 = 2.598)
START_OVER_RS = 30.0       # starting radius of the packet centre / R_S
PACKET_LENGTH_UM = 3.75    # PHYSICAL rms length of the packet along its motion [um] - a real, independent optical/
                           #   photon wavepacket size; NOT scaled to the hole (see BH_SIZE_UM above)
PACKET_WIDTH_UM = 1.5      # PHYSICAL rms width across its motion (both directions) [um]
KN_SPIN = 0.5               # a_hat >= 0 (as in the wavepacket code)
KN_CHARGE = 0.3             # rho_Q
P0_NORM = 6.0               # index normalisation radius (n(P0) = 1) -- only used with EDGE_OVER_RS = None
EDGE_OVER_RS = 15.0         # radius of the optical device / R_S (15 R_S = 30 M).  OUTSIDE it: VACUUM, n = 1 and no
                            #   dispersion.  The packet is CREATED at START_OVER_RS at t = 0 (it is not brought in from
                            #   infinity), there in vacuum, and flies straight and undistorted to the device.  INSIDE: the
                            #   same index profile as before, scaled so that n = 1 at the edge for LAMBDA_CENTER (a
                            #   constant factor bends no ray: same orbit); its dispersion starts at a flat entrance face
                            #   (plane x = -sqrt(R^2 - b^2)) so the whole packet starts dispersing at the same time.  The
                            #   central ray is placed on the orbit whose design impact parameter is b (Bouguer invariant).
                            #   None: the previous model -- dispersive everywhere, n(P0_NORM) = 1, n < 1 far out.
EDGE_HALF_WIDTH = 0.25      # [M] the edge and the entrance face are smooth (C2) over +- this

CAUCHY_A = 1.5              # same values as wave_packet_2D.py
CAUCHY_B = 5000              # nm^2
TIME_MODEL = "group"        # "group": travel time uses n_g (physical envelope speed); "phase": uses n

LAMBDA_CENTER = 550.0       # nm  (same as wave_packet_2D.py)
LAMBDA_SIGMA = 100.0        # nm
LAMBDA_RANGE_SIGMA = 3.0
N_WAVELENGTHS = 30          # distinct wavelengths in the spectrum (rays pick one, weighted by the Gaussian)

N_RAYS = 3000
N_SNAPSHOTS = 8
N_FRAMES = 121
DT = 0.06                   # time step [M/c]  (ray step ds = DT / n_g ~ 0.04-0.05, like STEP_SIZE=0.05)
SEED = 7
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "optical_wavepacket_3d")
VIEW = (24, -62)

# ---- DISPLAY-ONLY packet exaggeration (does not touch the physics) ------------------------------------
# At a realistic BH size the packet (a few um) is ~1e-9 of R_S: invisible next to the hole. In the panels that
# show the packet in the SAME frame as the hole (fig_overview, GIF top-left), each ray's OFFSET from the packet
# centre is multiplied by VIS_SCALE purely for the picture. The ray tracing, sizes and every printed / saved
# number use the real, unscaled packet. VIS_SCALE=None -> auto (packet drawn at ~VIS_TARGET_FRAC of the view
# width); override with --vis-scale (1 = off, true size).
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
    cfg["r_edge"] = None if cfg.get("edge_over_rs") is None else cfg["edge_over_rs"] * 2.0
    cfg["sigma_long"] = cfg["packet_length_um"] / M      # the packet keeps its physical size ...
    cfg["sigma_perp"] = cfg["packet_width_um"] / M       # ... so it is smaller/larger relative to the hole
    # rms diffraction angle of a minimum-uncertainty packet of rms width sigma_perp and wavelength lambda0
    cfg["sigma_theta"] = cfg["lam0"] * 1e-3 / (4.0 * np.pi * cfg["packet_width_um"])
    # display-only exaggeration for the shared-frame panels (fig_overview, GIF top-left): magnify each ray's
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
              f"view, GIF top-left) draw each ray's offset from the packet centre x{cfg['vis_scale']:.3g} for "
              f"visibility ONLY \u2014 the ray tracing and every printed/saved size use the real, unscaled packet "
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
# Colours (same mapping as the wavepacket code)
# =============================================================================
def wavelength_to_rgb(wl):
    wl = np.asarray(wl, dtype=float)
    wc = np.clip(wl, 380, 750)
    hue = 0.75 - (wc - 380) / (750 - 380) * 0.75
    return hsv_to_rgb(np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1))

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
# Continuous ray tracing for an ensemble of rays
# =============================================================================
def cauchy(lam, A, B):
    return A + B / lam ** 2


def cauchy_group(lam, A, B):
    return A + 3.0 * B / lam ** 2        # n_g / n_base = d(omega n)/d(omega) factor for n = n_base (A + B/lam^2)


def _switch(r, R, w=EDGE_HALF_WIDTH):
    """S = 1 for r <= R - w, 0 for r >= R + w, C2 quintic in between.  Returns (S, dS/dr)."""
    x = np.clip((np.asarray(r, float) - (R - w)) / (2.0 * w), 0.0, 1.0)
    return 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x), -30.0 * x ** 2 * (1.0 - x) ** 2 / (2.0 * w)


class Device:
    """
    The optical black hole as a device of radius R = cfg["r_edge"] in vacuum (EDGE_OVER_RS); everything else (r_sim,
    r_horizon, n_base, ...) is the repository object `obh`.  R = None: the previous, unbounded medium.
        ray path:    n_path = 1 + S(r) (q(r) - 1),   q = n_base(r) / n_base(R)     (colour independent)
        travel time: n_t = n_path [1 + D(x) (G_t(lambda)/G0 - 1)],  G_t = A + 3B/lambda^2 (group) or A + B/lambda^2
    S: 1 inside the sphere, 0 outside.  D: the dispersive region, 1 beyond the flat entrance face on the incoming side
    (x < 0) and inside the sphere on the outgoing side (x >= 0).
    """

    def __init__(self, obh, cfg):
        self.obh = obh
        self.R = cfg.get("r_edge")
        self.A, self.B, self.group = cfg["A"], cfg["B"], cfg["group"]
        self.G0 = float(cauchy(cfg["lam0"], self.A, self.B))
        self.x_face = None
        if self.R is not None:
            self.nR = float(obh.n_base(self.R))
            self.n_far = float(obh.n_base(1.0e6 * max(abs(cfg["b"]), self.R)))     # far-field level of the profile
            y0 = abs(self.launch_y(cfg["b"]))                           # the central ray's offset
            if self.R > y0:
                self.x_face = -float(np.sqrt(self.R ** 2 - y0 ** 2))

    def __getattr__(self, name):                       # r_sim, r_horizon, n_base, ... of the repository object
        if name.startswith("__") or "obh" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["obh"], name)

    def launch_y(self, b):
        """Offset of the central ray on the launch line: in vacuum the Bouguer invariant n r sin(psi) is the offset
        itself, and the profile's design orbit (impact parameter b) has invariant b q(infinity) = b n_far / n_R."""
        return b if self.R is None else b * self.n_far / self.nR

    def disp(self, x):
        if self.R is None:
            return np.ones(len(x))
        s_r = _switch(np.linalg.norm(x, axis=1), self.R)[0]
        if self.x_face is None:
            return s_r
        s_f = 1.0 - _switch(x[:, 0], self.x_face)[0]
        return np.where(x[:, 0] < 0.0, s_f, s_r)

    def path_index(self, r):
        """n_path and d ln n_path / dr at radius r (already clipped to the core)."""
        dr = 1e-6
        rm = np.maximum(r - dr, self.obh.r_sim + 1e-8)
        nb = self.obh.n_base(r)
        dlnq = (np.log(self.obh.n_base(r + dr)) - np.log(self.obh.n_base(rm))) / (r + dr - rm)
        q = nb / self.nR
        S, dS = _switch(r, self.R)
        n_p = 1.0 + S * (q - 1.0)
        return n_p, (dS * (q - 1.0) + S * q * dlnq) / n_p

    def n_t(self, x, lam, n_p):
        Gt = cauchy_group(lam, self.A, self.B) if self.group else cauchy(lam, self.A, self.B)
        return n_p * (1.0 + self.disp(x) * (Gt / self.G0 - 1.0))


def _ray_derivs(obh, x, v, lam, cfg):
    """
    Continuous ray equations in physical time (units M/c) for one ray per row:
        dx/dt = v / n_t ,     dv/dt = [grad ln n - (grad ln n . v) v] / n_t
    v = unit tangent, n = n_base(r) (A + B/lambda^2)  (the wavepacket-code index),
    n_t = n_g (group index, physical envelope speed) or n (--phase).  grad ln n is the numerical gradient
    of the repository index used in wave_packet_2D.py, evaluated for the wavelength of each ray.
    """
    r = np.linalg.norm(x, axis=1)
    rc = np.maximum(r, obh.r_sim + 1e-8)
    if getattr(obh, "R", None) is not None:                          # finite device in vacuum (EDGE_OVER_RS)
        n_p, dlnn_dr = obh.path_index(rc)
        n_t = obh.n_t(x, lam, n_p)
        g = (dlnn_dr / rc)[:, None] * x
        g_perp = g - np.sum(g * v, axis=1, keepdims=True) * v
        return v / n_t[:, None], g_perp / n_t[:, None]
    dr = 1e-6
    r_plus, r_minus = rc + dr, np.maximum(rc - dr, obh.r_sim + 1e-8)
    n = obh.n_wavelength(rc, lam)
    dlnn_dr = (obh.n_wavelength(r_plus, lam) - obh.n_wavelength(r_minus, lam)) / (r_plus - r_minus) / n
    n_base = n / cauchy(lam, cfg["A"], cfg["B"])
    n_t = n_base * (cauchy_group(lam, cfg["A"], cfg["B"]) if cfg["group"] else cauchy(lam, cfg["A"], cfg["B"]))
    g = (dlnn_dr / rc)[:, None] * x                                   # grad ln n = (d ln n/dr) x/r
    g_perp = g - np.sum(g * v, axis=1, keepdims=True) * v
    return v / n_t[:, None], g_perp / n_t[:, None]


def advance(obh, x, v, lam, alive, dt, cfg):
    """
    One RK4 time step for all live rays (in place). Same continuous ray tracing as wave_packet_2D.py
    (gradient of ln n of the repository profile), but in 3D, fourth order and in physical time, so that
    the spatial path of a ray does not depend on the numerical step that its own group index implies.
    """
    a = np.nonzero(alive)[0]
    if a.size == 0:
        return
    x0, v0, l0 = x[a], v[a], lam[a]
    k1x, k1v = _ray_derivs(obh, x0, v0, l0, cfg)
    k2x, k2v = _ray_derivs(obh, x0 + 0.5 * dt * k1x, v0 + 0.5 * dt * k1v, l0, cfg)
    k3x, k3v = _ray_derivs(obh, x0 + 0.5 * dt * k2x, v0 + 0.5 * dt * k2v, l0, cfg)
    k4x, k4v = _ray_derivs(obh, x0 + dt * k3x, v0 + dt * k3v, l0, cfg)
    xn = x0 + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    vn = v0 + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    x[a], v[a] = xn, vn
    alive &= np.linalg.norm(x, axis=1) >= obh.r_sim


def make_packet(cfg, rng, yc=None):
    """The packet is CREATED here, at t = 0, centred at the start radius (nothing is propagated in from infinity):
    a 3-D Gaussian cloud of rays all travelling along +x, centre offset yc (default b) from the x axis."""
    n = cfg["n"]
    yc = cfg["b"] if yc is None else yc
    xc = -np.sqrt(cfg["r_start"] ** 2 - yc ** 2)
    off = np.column_stack([rng.normal(0, cfg["sigma_long"], n),
                           rng.normal(0, cfg["sigma_perp"], n),
                           rng.normal(0, cfg["sigma_perp"], n)])
    off[0] = 0.0
    x = np.array([xc, yc, 0.0])[None, :] + off
    v = np.tile([1.0, 0.0, 0.0], (n, 1))
    if cfg.get("diffraction", False):                   # optional diffraction spread of the packet
        v[:, 1:] = rng.normal(0.0, cfg["sigma_theta"], (n, 2))
        v[0] = [1.0, 0.0, 0.0]
        v /= np.linalg.norm(v, axis=1, keepdims=True)

    if cfg["gaussian"]:
        lo, hi = cfg["lam0"] - cfg["range_sigma"] * cfg["lam_sigma"], cfg["lam0"] + cfg["range_sigma"] * cfg["lam_sigma"]
        grid = np.linspace(lo, hi, cfg["n_wl"])
        w = np.exp(-0.5 * ((grid - cfg["lam0"]) / cfg["lam_sigma"]) ** 2)
    else:
        grid = np.linspace(380.0, 750.0, cfg["n_wl"])
        w = np.ones_like(grid)
    lam = rng.choice(grid, size=n, p=w / w.sum())
    lam[0] = grid[np.argmin(np.abs(grid - cfg["lam0"]))]
    return x, v, lam, grid, w


def central_track(obh, cfg, x, v, lam, dt, t_max=4000.0):
    xc, vc, lc = x[:1].copy(), v[:1].copy(), lam[:1]
    alive = np.array([True])
    T, P = [0.0], [xc[0].copy()]
    t, absorbed, returned = 0.0, False, False
    while t < t_max:
        advance(obh, xc, vc, lc, alive, dt, cfg)
        t += dt
        T.append(t); P.append(xc[0].copy())
        if not alive[0]:
            absorbed = True
            break
        if np.linalg.norm(xc[0]) > cfg["r_start"] and xc[0] @ vc[0] > 0 and t > 5:
            returned = True
            break
    return np.array(T), np.array(P), absorbed, returned


def run(cfg, obh):
    # Defensive defaults: if cfg was built by hand and is missing any of these run-only keys,
    # fall back to the script's own defaults instead of crashing with a KeyError.
    cfg.setdefault("seed", SEED)
    cfg.setdefault("n", N_RAYS)
    cfg.setdefault("frames", N_FRAMES)
    cfg.setdefault("dt", DT)
    cfg.setdefault("t_max", None)

    rng = np.random.default_rng(cfg["seed"])
    x, v, lam, grid, weights = make_packet(cfg, rng, obh.launch_y(cfg["b"]) if hasattr(obh, "launch_y") else None)
    n = cfg["n"]
    T, P, absorbed, returned = central_track(obh, cfg, x, v, lam, cfg["dt"])
    if absorbed:
        print("Central ray is absorbed by the horizon: showing the evolution up to its absorption.")

    # "Extended mode": when the central ray returns to the start radius, the interesting (near-hole)
    # part of the trajectory is over well before the packet has flown back out to a comparable
    # distance on the far side, so the run is extended 10x past that point purely so the far-field
    # panels (time series, GIF shift panel) show it relaxing back to n=1. T_snap_max marks the end of
    # the "interesting" (near-hole) window used for snapshots and the scene/GIF views; T_end is the
    # full length actually integrated.
    T_snap_max = T[-1] * (1.02 if returned else 1.0)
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
        print(f"[setup] run duration set manually: integrating only to t = {T_end:g} M/c "
              f"(overriding the automatic absorption/return-based length)")

    spf = int(np.ceil(T_end / ((nfr - 1) * cfg["dt"])))
    dt = T_end / ((nfr - 1) * spf)
    print(f"central ray: b_inf = {cfg['b']} M, T_end = {T_end:.1f} M/c, dt = {dt:.4f}, "
          f"{(nfr - 1) * spf} steps x {n} rays")

    alive = np.ones(n, bool)
    frames = np.empty((nfr, n, 3), np.float64)
    alive_f = np.empty((nfr, n), bool)
    t0 = time.time()
    for k in range((nfr - 1) * spf + 1):
        if k % spf == 0:
            frames[k // spf] = x
            alive_f[k // spf] = alive
        advance(obh, x, v, lam, alive, dt, cfg)
    print(f"ray tracing done in {time.time() - t0:.1f} s")
    times = np.linspace(0, (nfr - 1) * spf * dt, nfr)
    return dict(times=times, pos=frames, alive=alive_f, lam=lam, grid=grid, weights=weights,
                T_end=T_end, T_snap_max=T_snap_max, returned=returned)


# =============================================================================
# Diagnostics
# =============================================================================
def choose_snapshots(res, k):
    pc = res["pos"][:, 0, :].astype(float)
    valid = res["times"] <= res["T_snap_max"]
    pc_valid = pc[valid]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pc_valid, axis=0), axis=1))])
    idx = np.array([int(np.argmin(np.abs(s - t))) for t in np.linspace(0, s[-1], k)])
    return np.unique(idx)


# Packet size: rms extent in the FIXED frame of the packet (not the principal axes, which swap places when two sizes
# cross):  sigma_L = length along the direction of travel, sigma_W = width across it in the orbital plane,
# sigma_H = height out of the orbital plane.  st["sig"][:, 0/1/2] = sigma_L / sigma_W / sigma_H.
SIZE_LABELS = ("σ_L (length, along the motion)", "σ_W (width, in the orbital plane)", "σ_H (height, out of the plane)")


def stats(res, cfg, obh):
    F, n, _ = res["pos"].shape
    act = res["alive"]
    pc = res["pos"][:, 0, :].astype(float)
    vdir = np.gradient(pc, res["times"], axis=0)
    vdir /= np.linalg.norm(vdir, axis=1, keepdims=True) + 1e-12
    sig, sig_long, slope = np.zeros((F, 3)), np.zeros(F), np.zeros(F)
    for j in range(F):
        p = res["pos"][j][act[j]].astype(float)
        if len(p) > 10:
            c = p.mean(0)
            e_L, e_W, e_H = packet_axes(pc[j], vdir[j])
            sig[j] = [((p - c) @ e_L).std(), ((p - c) @ e_W).std(), ((p - c) @ e_H).std()]   # sigma_L, _W, _H
            xi = (p - c) @ vdir[j]
            sig_long[j] = sig[j][0]
            slope[j] = np.polyfit(res["lam"][act[j]], xi, 1)[0]                # M per nm
    span = 4.0 * cfg["lam_sigma"]                                               # +-2 sigma of the spectrum
    r_c = np.linalg.norm(pc, axis=1)
    if getattr(obh, "R", None) is not None:
        n_p = obh.path_index(np.maximum(r_c, obh.r_sim + 1e-8))[0]
        Gg = cauchy_group(cfg["lam0"], cfg["A"], cfg["B"])
        ng_c = n_p * (1.0 + obh.disp(pc) * (Gg / obh.G0 - 1.0))
    else:
        ng_c = obh.n_base(np.maximum(r_c, obh.r_sim + 1e-8)) * cauchy_group(cfg["lam0"], cfg["A"], cfg["B"])
    return dict(active=act, vdir=vdir, sig=sig, sig_long=sig_long, chirp=slope * span,
                slope=slope, frac_abs=1 - act.mean(axis=1), r_c=r_c, ng_c=ng_c, span=span)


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


def draw_bh(ax, obh):
    R = obh.r_sim
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(R * np.cos(u) * np.sin(v), R * np.sin(u) * np.sin(v), R * np.cos(v),
                    color="#e8e8e8", shade=True, alpha=1.0, linewidth=0)
    t = np.linspace(0, 2 * np.pi, 200)
    if obh.r_sim > obh.r_horizon + 1e-3:                                  # KN counter-rotating: inner horizon
        ax.plot(obh.r_horizon * np.cos(t), obh.r_horizon * np.sin(t), 0 * t, color="gray", ls="--", lw=1)


def ellipsoid(ax, c, cov, color="white", alpha=0.35):
    w, V = np.linalg.eigh(cov)
    u, v = np.mgrid[0:2 * np.pi:16j, 0:np.pi:9j]
    sph = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], axis=-1)
    pts = c + (sph * np.sqrt(np.clip(w, 0, None))) @ V.T
    ax.plot_wireframe(pts[..., 0], pts[..., 1], pts[..., 2], color=color, alpha=alpha, lw=0.4)


def equal_limits(ax, c, W):
    ax.set_xlim(c[0] - W, c[0] + W); ax.set_ylim(c[1] - W, c[1] + W); ax.set_zlim(c[2] - W, c[2] + W)
    ax.set_box_aspect((1, 1, 1))


def window(res, st, pc, j, vis=1.0):
    """Per-panel zoom: 1.3 x the 98th-percentile extent of the DISPLAYED cloud (vis applied before the floor)."""
    p = (res["pos"][j][st["active"][j]].astype(float) - pc[j]) * vis
    return max(1.3 * np.percentile(np.linalg.norm(p, axis=1), 98), 1.5) if len(p) else 2.0


def title_info(cfg, st, res, j, k):
    return (f"({k + 1})  t = {res['times'][j]:.0f} M/c,  r = {st['r_c'][j]:.1f} M\n"
            f"σ_L, σ_W, σ_H = {st['sig'][j][0]:.2f}, {st['sig'][j][1]:.2f}, {st['sig'][j][2]:.2f} M   "
            f"absorbed {100 * st['frac_abs'][j]:.0f}%\n"
            f"red-to-blue lag Δξ = {st['chirp'][j]:+.2f} M")


# =============================================================================
# Figures
# =============================================================================
def _topdown(ax, res, st, snaps, cfg, obh):
    """Orbital-plane (x-y) projection of the packet at the numbered snapshots."""
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    ax.set_facecolor("black")
    ax.add_patch(plt.Circle((0, 0), obh.r_sim, color="#e8e8e8", zorder=1))
    if obh.r_sim > obh.r_horizon + 1e-3:
        ax.add_patch(plt.Circle((0, 0), obh.r_horizon, fill=False, ec="gray", ls="--", lw=1.0, zorder=2))
    if getattr(obh, "R", None) is not None:                       # edge of the device (vacuum outside)
        ax.add_patch(plt.Circle((0, 0), obh.R, fill=False, ec="#7fd1b9", ls="--", lw=1.0, zorder=1))
        if obh.x_face is not None:
            ax.axvline(obh.x_face, color="#7fd1b9", ls=":", lw=0.9)
    ax.plot(pc_valid[:, 0], pc_valid[:, 1], color="white", lw=0.9, alpha=0.6)
    vis = cfg.get("vis_scale", 1.0)
    rng = np.random.default_rng(1)
    allp = []
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(1200, len(idx)), replace=False)
        P = res["pos"][j][idx].astype(float)
        Pd = pc[j][None, :] + (P - pc[j][None, :]) * vis          # display-only: offset from centre magnified
        ax.scatter(Pd[:, 0], Pd[:, 1], c=wavelength_to_rgb(res["lam"][idx]), s=3, alpha=0.7, rasterized=True)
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


def fig_overview(res, st, snaps, cfg, obh, out):
    fig = plt.figure(figsize=(17, 8.6), facecolor="black")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.03, left=0.0, right=0.98, top=0.90, bottom=0.05)
    ax = fig.add_subplot(gs[0], projection="3d")
    _dark_axes(ax)
    draw_bh(ax, obh)
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    ax.plot(*pc_valid.T, color="white", lw=0.8, alpha=0.7)
    vis = cfg.get("vis_scale", 1.0)
    rng = np.random.default_rng(0)
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(350, len(idx)), replace=False)
        Pd = pc[j][None, :] + (res["pos"][j][idx].astype(float) - pc[j][None, :]) * vis   # display-only
        ax.scatter(*Pd.T, c=wavelength_to_rgb(res["lam"][idx]), s=2.5, alpha=0.6,
                   depthshade=False, rasterized=True)
        ax.text(*(pc[j] + np.array([0, 0, 3.0])), f"{k + 1}", color="white", fontsize=12,
                fontweight="bold", ha="center")
    R = cfg["r_start"] * 1.05
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(-R * 0.6, R * 0.6)
    ax.set_box_aspect((1, 1, 0.6)); ax.view_init(*VIEW)
    ax.set_xlabel("x / M", color="white"); ax.set_ylabel("y / M", color="white"); ax.set_zlabel("z / M", color="white")
    vis_note = f"  (cloud \u00d7{vis:.2g} actual size for visibility)" if vis > 1.0 + 1e-9 else ""
    ax.set_title("3D scene (white sphere = absorbing core)" + vis_note, color="white", fontsize=11)
    ax2 = fig.add_subplot(gs[1])
    _topdown(ax2, res, st, snaps, cfg, obh)
    ax2.set_title("orbital-plane view (z = 0 projection)" + vis_note, color="white", fontsize=11)
    fig.suptitle(f"Optical {cfg['mode'].replace('_', '-').title()} analogue: wavepacket (one ray per point/colour) "
                 f"at the numbered snapshots\nn = n_base (A + B/λ²), A = {cfg['A']:g}, B = {cfg['B']:g} nm²"
                 + (f" inside r = {cfg['r_edge']:g} M, vacuum outside" if cfg.get("r_edge") is not None else "") + "   "
                 "colour = vacuum wavelength of each ray", color="white", fontsize=12)
    stamp(fig, cfg)
    _save_dark(fig, out, 150); plt.close(fig)
    print("Saved", out)


def fig_overview_timeseries(res, st, snaps, cfg, obh, out):
    """Combined figure: the overview scene (3D scene + orbital-plane view) on top, the single-panel time series
    (packet dimensions vs time) on the bottom. Used instead of separate fig_overview/fig_timeseries files when
    COMBINE_OVERVIEW_TIMESERIES (or --combine) is on. Content of each panel is identical to the separate figures."""
    t = res["times"]
    fig = plt.figure(figsize=(17, 13.6), facecolor="black")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1.55, 1], wspace=0.03, hspace=0.28,
                          left=0.05, right=0.98, top=0.92, bottom=0.06)

    ax = fig.add_subplot(gs[0, 0], projection="3d")
    _dark_axes(ax)
    draw_bh(ax, obh)
    pc = res["pos"][:, 0, :]
    valid = res["times"] <= res["T_snap_max"]                     # interesting (near-hole) window only
    pc_valid = pc[valid]
    ax.plot(*pc_valid.T, color="white", lw=0.8, alpha=0.7)
    vis = cfg.get("vis_scale", 1.0)
    rng = np.random.default_rng(0)
    for k, j in enumerate(snaps):
        idx = np.flatnonzero(st["active"][j])
        idx = rng.choice(idx, size=min(350, len(idx)), replace=False)
        Pd = pc[j][None, :] + (res["pos"][j][idx].astype(float) - pc[j][None, :]) * vis   # display-only
        ax.scatter(*Pd.T, c=wavelength_to_rgb(res["lam"][idx]), s=2.5, alpha=0.6,
                   depthshade=False, rasterized=True)
        ax.text(*(pc[j] + np.array([0, 0, 3.0])), f"{k + 1}", color="white", fontsize=12,
                fontweight="bold", ha="center")
    R = cfg["r_start"] * 1.05
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(-R * 0.6, R * 0.6)
    ax.set_box_aspect((1, 1, 0.6)); ax.view_init(*VIEW)
    ax.set_xlabel("x / M", color="white"); ax.set_ylabel("y / M", color="white"); ax.set_zlabel("z / M", color="white")
    vis_note = f"  (cloud \u00d7{vis:.2g} actual size for visibility)" if vis > 1.0 + 1e-9 else ""
    ax.set_title("3D scene (white sphere = absorbing core)" + vis_note, color="white", fontsize=11)
    ax2 = fig.add_subplot(gs[0, 1])
    _topdown(ax2, res, st, snaps, cfg, obh)
    ax2.set_title("orbital-plane view (z = 0 projection)" + vis_note, color="white", fontsize=11)

    a = fig.add_subplot(gs[1, :])
    a.set_facecolor("black"); a.tick_params(colors="white"); a.grid(alpha=0.15)
    for s in a.spines.values():
        s.set_color("white")
    for j in snaps:
        a.axvline(t[j], color="white", ls=":", lw=0.6, alpha=0.5)
    for i, (lab, c) in enumerate(zip(SIZE_LABELS, ("#ff6666", "#66ff99", "#66aaff"))):
        a.plot(t, st["sig"][:, i], color=c, label=lab, lw=1.6)
    a.set_ylabel("packet size [M]", color="white")
    a.set_title("Packet dimensions in its own frame (length, width, height)", color="white", fontsize=10)
    leg = a.legend(facecolor="black", edgecolor="white", fontsize=8)
    for tx in leg.get_texts():
        tx.set_color("white")
    a.set_xlabel("time t [M/c]", color="white")

    fig.suptitle(f"Optical {cfg['mode'].replace('_', '-').title()} analogue: wavepacket (one ray per point/colour) "
                 f"at the numbered snapshots\nn = n_base (A + B/λ²), A = {cfg['A']:g}, B = {cfg['B']:g} nm²"
                 + (f" inside r = {cfg['r_edge']:g} M, vacuum outside" if cfg.get("r_edge") is not None else "") + "   "
                 "colour = vacuum wavelength of each ray", color="white", fontsize=12)
    stamp(fig, cfg)
    _save_dark(fig, out, 150); plt.close(fig)
    print("Saved", out)


def _strip(fig, cfg):
    ax = fig.add_axes([0.3, 0.03, 0.4, 0.018])
    wl = np.linspace(250, 850, 300)
    ax.imshow(wavelength_to_rgb(wl)[None], aspect="auto", extent=(250, 850, 0, 1))
    ax.set_yticks([]); ax.tick_params(colors="white", labelsize=7)
    ax.set_xlabel("vacuum wavelength of each ray (nm)", color="white", fontsize=8, labelpad=1)
    for s in ax.spines.values():
        s.set_color("white")


def fig_snapshots(res, st, snaps, cfg, obh, out):
    K = len(snaps)
    ncol = 4 if K > 4 else K
    nrow = int(np.ceil(K / ncol))
    fig = plt.figure(figsize=(4.6 * ncol, 5.4 * nrow + 0.6), facecolor="black")
    pc = res["pos"][:, 0, :].astype(float)
    vis = cfg.get("vis_scale", 1.0)
    for k, j in enumerate(snaps):
        ax = fig.add_subplot(nrow, ncol, k + 1, projection="3d")
        _dark_axes(ax)
        a = st["active"][j]
        p = (res["pos"][j][a].astype(float) - pc[j]) * vis          # display-only magnification
        ax.scatter(*p.T, c=wavelength_to_rgb(res["lam"][a]), s=5, alpha=0.75, depthshade=True)
        if a.sum() > 10:
            ellipsoid(ax, p.mean(0), np.cov(p.T))
        ax.scatter([0], [0], [0], color="white", s=14, marker="+")
        W = window(res, st, pc, j, vis)
        to_bh = -pc[j] / (np.linalg.norm(pc[j]) + 1e-12)
        ax.quiver(0, 0, 0, *(to_bh * 0.75 * W), color="#66ccff", arrow_length_ratio=0.15, lw=1.6)
        ax.quiver(0, 0, 0, *(st["vdir"][j] * 0.75 * W), color="#ffdd55", arrow_length_ratio=0.15, lw=1.6)
        equal_limits(ax, np.zeros(3), W); ax.view_init(*VIEW)
        box_note = f"  (\u00d7{vis:.2g} actual size)" if vis > 1.0 + 1e-9 else ""
        ax.set_title(title_info(cfg, st, res, j, k) + f"\nbox = ±{W:.1f} M{box_note}", color="white", fontsize=8.5)
    fig.suptitle("Wavepacket reconstructed from the traced rays (each panel zoomed on the central ray)\n"
                 "blue arrow → black hole,  yellow arrow → direction of travel,  wireframe = 1σ ellipsoid,  "
                 "colour = ray wavelength"
                 + (f"   (cloud shape \u00d7{vis:.2g} actual size \u2014 real \u03c3 given per panel above)"
                    if vis > 1.0 + 1e-9 else ""),
                 color="white", fontsize=11)
    _strip(fig, cfg)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.08, wspace=0.0, hspace=0.26)
    stamp(fig, cfg)
    _save_dark(fig, out, 160); plt.close(fig)
    print("Saved", out)


def fig_dephasing(res, st, snaps, cfg, out):
    K = len(snaps)
    ncol = 4 if K > 4 else K
    nrow = int(np.ceil(K / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow), facecolor="black", squeeze=False)
    pc = res["pos"][:, 0, :].astype(float)
    for k, j in enumerate(snaps):
        ax = axs[k // ncol][k % ncol]
        ax.set_facecolor("black"); ax.tick_params(colors="white", labelsize=7)
        for s in ax.spines.values():
            s.set_color("white")
        a = st["active"][j]
        p = res["pos"][j][a].astype(float)
        xi = (p - p.mean(0)) @ st["vdir"][j]
        lam = res["lam"][a]
        ax.scatter(lam, xi, c=wavelength_to_rgb(lam), s=3, alpha=0.7)
        xx = np.array([lam.min(), lam.max()])
        ax.plot(xx, st["slope"][j] * (xx - lam.mean()), color="white", lw=1.0, ls="--")
        ax.set_title(f"({k + 1}) t = {res['times'][j]:.0f}:  Δξ(±2σ) = {st['chirp'][j]:+.2f} M",
                     color="white", fontsize=9)
        ax.set_xlabel("wavelength (nm)", color="white", fontsize=8)
        ax.set_ylabel("ξ: position along travel [M]", color="white", fontsize=8)
        ax.grid(alpha=0.15)
    for k in range(K, nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    fig.suptitle("Dephasing: where each wavelength sits along the direction of travel "
                 "(blue = slower group velocity, lags behind; red leads)", color="white", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    stamp(fig, cfg)
    _save_dark(fig, out, 150); plt.close(fig)
    print("Saved", out)


def fig_timeseries(res, st, snaps, cfg, out):
    t = res["times"]
    fig, a = plt.subplots(1, 1, figsize=(10, 4.5), facecolor="black")
    a.set_facecolor("black"); a.tick_params(colors="white"); a.grid(alpha=0.15)
    for s in a.spines.values():
        s.set_color("white")
    for j in snaps:
        a.axvline(t[j], color="white", ls=":", lw=0.6, alpha=0.5)

    for i, (lab, c) in enumerate(zip(SIZE_LABELS, ("#ff6666", "#66ff99", "#66aaff"))):
        a.plot(t, st["sig"][:, i], color=c, label=lab, lw=1.6)
    a.set_ylabel("packet size [M]", color="white")
    a.set_title("Packet dimensions in its own frame (length, width, height)", color="white", fontsize=10)
    leg = a.legend(facecolor="black", edgecolor="white", fontsize=8)
    for tx in leg.get_texts():
        tx.set_color("white")
    a.set_xlabel("time t [M/c]", color="white")

    fig.tight_layout()
    stamp(fig, cfg)
    _save_dark(fig, out, 150); plt.close(fig)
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


def make_gif(res, st, cfg, obh, out, every=1, dpi=70):
    """
    Animation, four panels:  orbital-plane overview (yellow box = zoom window) | 3D zoom co-moving with the packet
    | packet shape along/across the motion | dephasing (position along the motion vs wavelength of each ray).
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
        lam = res["lam"][a]
        cols = wavelength_to_rgb(lam)
        P3 = res["pos"][j][a].astype(float)
        e_par, e_1, e_2 = packet_axes(pc[j], st["vdir"][j])
        rel = P3 - pc[j]                                           # REAL offsets: used for dephasing + sigma below
        xi_par, xi_1, xi_2 = rel @ e_par, rel @ e_1, rel @ e_2
        rel_d = rel * vis                                          # DISPLAY-ONLY offsets: used for the shape panels
        xi_par_d, xi_1_d, _ = rel_d @ e_par, rel_d @ e_1, rel_d @ e_2

        axA.cla(); _style2d(axA)
        axA.add_patch(plt.Circle((0, 0), obh.r_sim, color="#e8e8e8", zorder=1))
        if obh.r_sim > obh.r_horizon + 1e-3:
            axA.add_patch(plt.Circle((0, 0), obh.r_horizon, fill=False, ec="gray", ls="--", lw=1.0, zorder=2))
        axA.plot(pc[:j + 1, 0], pc[:j + 1, 1], color="white", lw=0.8, alpha=0.6)
        P3d = pc[j][None, :] + rel_d
        axA.scatter(P3d[:, 0], P3d[:, 1], c=cols, s=2.5, alpha=0.75, rasterized=True)
        axA.add_patch(plt.Rectangle((pc[j, 0] - W, pc[j, 1] - W), 2 * W, 2 * W, fill=False, ec="#ffdd55", lw=0.8))
        axA.set_xlim(-R, R); axA.set_ylim(-R, R); axA.set_aspect("equal")
        axA.set_xlabel("x / M", color="white", fontsize=8); axA.set_ylabel("y / M", color="white", fontsize=8)
        axA.set_title(f"orbital plane (grey disc = absorbing core){vis_note}", color="white", fontsize=9)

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
        axD.scatter(lam, xi_par, c=cols, s=4, alpha=0.7, rasterized=True)      # REAL: physical chirp/lag, unmagnified
        if len(lam) > 10:
            x_fit = np.array([res["grid"].min(), res["grid"].max()])
            axD.plot(x_fit, np.polyval(np.polyfit(lam, xi_par, 1), x_fit), color="white", ls="--", lw=1.0)
        lim = max(3.3 * (xi_par.std() if len(xi_par) > 3 else 1.0), 0.5)
        axD.set_ylim(-lim, lim)
        axD.set_xlabel("vacuum wavelength of the ray  [nm]", color="white", fontsize=8)
        axD.set_ylabel("position along the motion  [M]", color="white", fontsize=8)
        axD.set_title(f"dephasing: red-to-blue lag \u0394\u03be(\u00b12\u03c3) = {st['chirp'][j]:+.2f} M = "
                      f"{fmt_len(st['chirp'][j] * M)}", color="white", fontsize=9)

        s_par = xi_par.std() if len(xi_par) > 3 else 0.0            # REAL (unmagnified) rms sizes for the readout
        s1 = xi_1.std() if len(xi_1) > 3 else 0.0
        s2 = xi_2.std() if len(xi_2) > 3 else 0.0
        ttl.set_text(f"t = {t[j]:.1f} M/c = {fmt_time(t[j], M)}   |   central ray at r = {st['r_c'][j]:.1f} M "
                     f"= {fmt_len(st['r_c'][j] * M)}   |   absorbed {100 * st['frac_abs'][j]:.0f} %\n"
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


# ---- engine-specific pieces (optical analogue) -----------------------------------------------------------------
_P_WL_LABEL = r"vacuum wavelength $\lambda$ of the ray (nm)"


def _p_wl_bar(fig, cax, cfg, res, orientation="vertical"):
    win = colour_window(cfg)
    if win is None:
        return _p_wl_colorbar(fig, cax, *_p_wl_range(res), _P_WL_LABEL, orientation=orientation)
    return _p_wl_colorbar_stretched(fig, cax, win, _P_WL_LABEL, orientation)


def _p_wl_range(res):
    """Colour-bar range = the spectrum actually traced, rounded out to 50 nm."""
    lam = np.asarray(res["lam"], dtype=float)
    return 50.0 * np.floor(lam.min() / 50.0), 50.0 * np.ceil(lam.max() / 50.0)


def _p_hole3d(ax, obh):
    R = obh.r_sim
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(R * np.cos(u) * np.sin(v), R * np.sin(u) * np.sin(v), R * np.cos(v), color="0.25",
                    shade=False, linewidth=0, zorder=1)
    t = np.linspace(0, 2 * np.pi, 300)
    if obh.r_sim > obh.r_horizon + 1e-3:                              # KN counter-rotating: inner horizon
        ax.plot(obh.r_horizon * np.cos(t), obh.r_horizon * np.sin(t), 0 * t, color=_P_ORANGE, lw=0.7, ls="--")
    if getattr(obh, "R", None) is not None:                           # edge of the device (vacuum outside)
        ax.plot(obh.R * np.cos(t), obh.R * np.sin(t), 0 * t, color="0.45", lw=0.6, ls="--")


def _p_hole2d(ax, obh):
    ax.add_patch(plt.Circle((0, 0), obh.r_sim, color="0.25", zorder=3))
    if obh.r_sim > obh.r_horizon + 1e-3:
        ax.add_patch(plt.Circle((0, 0), obh.r_horizon, fill=False, ec=_P_ORANGE, lw=0.7, ls="--", zorder=3))
    if getattr(obh, "R", None) is not None:                           # edge of the device and its entrance face
        ax.add_patch(plt.Circle((0, 0), obh.R, fill=False, ec="0.45", lw=0.6, ls="--", zorder=1))
        if obh.x_face is not None:
            ax.axvline(obh.x_face, color="0.45", lw=0.6, ls=":", zorder=1)


def _p_colour_of(res, cfg=None):
    rgb = display_rgb(res["lam"], colour_window(cfg) if cfg is not None else None)
    return lambda j: rgb


def _p_lag_fmt(lags_um):
    """Formatter for signed lengths sharing ONE unit (chosen from the largest value): '+1.53 um'."""
    big = max(np.max(np.abs(lags_um)), 1e-30)
    unit, f = next(((u, f) for u, f in (("km", 1e9), ("m", 1e6), ("mm", 1e3), ("µm", 1.0), ("nm", 1e-3),
                                         ("pm", 1e-6)) if big >= f), ("pm", 1e-6))
    dec = 2 if big / f < 10 else (1 if big / f < 100 else 0)
    return lambda x: ("+" if x > 0 else "−" if x < 0 else "") + f"{abs(x) / f:.{dec}f} {unit}"


# ---- shared panels ------------------------------------------------------------------------------------------
def _p_scene(ax3, ax2, res, st, snaps, cfg, obh, colour_of):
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
    # orbital-plane limits: the path (and the drawn clouds), with the core, cropped tightly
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
    _p_hole3d(ax3, obh)
    ax3.plot(*pcv.T, color="0.35", lw=0.7)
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
    _p_hole2d(ax2, obh)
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


def _p_sizes(a, res, st, snaps, cfg):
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
    a.set_xlabel(r"time $t$ ($M/c$)")
    a.set_ylabel(f"packet size ({unit})")
    a.grid(alpha=0.25, lw=0.4)
    a.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.3)


# ---- figures --------------------------------------------------------------------------------------------------
def paper_overview(res, st, snaps, cfg, obh, out, timeseries=False):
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
        _p_scene(ax3, ax2, res, st, snaps, cfg, obh, _p_colour_of(res, cfg))
        # the top view is drawn with equal axes: put the colour bar right next to where it really ends
        fig.canvas.draw()
        pos = ax2.get_position()
        cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012 if colour_window(cfg) is None else 0.022, pos.height])
        _p_wl_bar(fig, cax, cfg, res)
        fig.text(0.01, top, "(a)", fontweight="bold", va="top")
        fig.text(pos.x0 - 0.065, pos.y1, "(b)", fontweight="bold", va="top")
        if timeseries:
            a = fig.add_axes([0.085, 0.42 / H, 0.89, 1.55 / H])
            _p_sizes(a, res, st, snaps, cfg)
            fig.text(0.01, (0.42 + 1.55 + 0.12) / H, "(c)", fontweight="bold", va="top")
        _save_paper(fig, out)


def paper_timeseries(res, st, snaps, cfg, out):
    W, H = float(PAPER_COL_WIDTH_IN), 2.5
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        a = fig.add_axes([0.17, 0.17, 0.79, 0.73])
        _p_sizes(a, res, st, snaps, cfg)
        _save_paper(fig, out)


def paper_snapshots(res, st, snaps, cfg, obh, out):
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
    rgb = display_rgb(res["lam"], colour_window(cfg))
    lag = _p_lag_fmt(st["chirp"][snaps] * M)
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
            ax.scatter(*p.T, c=rgb[a], s=1.5, alpha=0.75, depthshade=False, linewidths=0, rasterized=True)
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
            # title: 3 short lines, sizes in PHYSICAL units
            absd = 100 * st["frac_abs"][j]
            xc = (col + 0.5) * cw / W
            yt = (y_cell + cell_h + title_h - 0.04) / H
            fig.text(xc, yt, rf"({k + 1})  $t = {res['times'][j]:.0f}\,M/c$,  $r = {st['r_c'][j]:.1f}\,M$",
                     ha="center", va="top", fontsize=F - 0.5, fontweight="bold")
            fig.text(xc, yt - 0.165 / H, r"red$-$blue lag $\Delta\xi$ = " + lag(st["chirp"][j] * M)
                     + (f",  absorbed {absd:.0f} %" if absd >= 0.5 else ""), ha="center", va="top", fontsize=F - 1)
            fig.text(xc, yt - 0.315 / H, r"$\sigma_{L,W,H}$ = " + _fmt3(st["sig"][j] * M), ha="center", va="top",
                     fontsize=F - 1)
            fig.text((col * cw + 0.08) / W, (y_cell + 0.04) / H, r"box $\pm$" + fmt_len(Wd / vis * M),
                     ha="left", va="bottom", fontsize=F - 2, color="0.3")
        # footer: legend of the symbols + wavelength colour bar
        handles = [Line2D([], [], color=_P_BLUE, lw=1.4), Line2D([], [], color=_P_GOLD, lw=1.4),
                   Line2D([], [], color="0.25", lw=0.8, alpha=0.7),
                   Line2D([], [], color="black", marker="+", ls="none", markersize=6)]
        labels = ["towards the core", "direction of travel", r"1$\sigma$ ellipsoid", "central ray"]
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.06 / H), ncol=2, frameon=False,
                   fontsize=F - 1, handlelength=1.4, columnspacing=1.0, borderaxespad=0.0)
        cax = fig.add_axes([0.56, 0.30 / H, 0.40, (0.07 if colour_window(cfg) is None else 0.13) / H])
        _p_wl_bar(fig, cax, cfg, res, orientation="horizontal")
        _save_paper(fig, out)


def paper_dephasing(res, st, snaps, cfg, out):
    """Position of every ray along the direction of travel against its wavelength, at each snapshot."""
    F = PAPER_FONT_PT
    K = len(snaps)
    ncol = 4 if K > 4 else K
    nrow = int(np.ceil(K / ncol))
    W = float(PAPER_FIG_WIDTH_IN)
    M = cfg["M_um"]
    left, right, top_m, bot_m, gap_x, gap_y = 0.55, 0.08, 0.08, 0.45, 0.32, 0.42
    cell_w = (W - left - right - (ncol - 1) * gap_x) / ncol
    cell_h = 1.30
    H = top_m + bot_m + nrow * cell_h + (nrow - 1) * gap_y
    lag = _p_lag_fmt(st["chirp"][snaps] * M)
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        axs = []
        for k, j in enumerate(snaps):
            row, col = divmod(k, ncol)
            x = left + col * (cell_w + gap_x)
            y = H - top_m - (row + 1) * cell_h - row * gap_y
            ax = fig.add_axes([x / W, y / H, cell_w / W, cell_h / H], sharex=axs[0] if axs else None)
            axs.append(ax)
            a = st["active"][j]
            p = res["pos"][j][a].astype(float)
            xi = (p - p.mean(0)) @ st["vdir"][j] * M                        # micrometres
            lam = res["lam"][a]
            ax.scatter(lam, xi, c=display_rgb(lam, colour_window(cfg)), s=1.0, alpha=0.6, linewidths=0,
                       rasterized=True)
            xx = np.array([lam.min(), lam.max()])
            ax.plot(xx, st["slope"][j] * M * (xx - lam.mean()), color="black", lw=0.8, ls="--")
            _p_halo(ax.text(0.03, 0.97, rf"({k + 1})  $t = {res['times'][j]:.0f}\,M/c$", transform=ax.transAxes,
                            ha="left", va="top", fontsize=F - 1, fontweight="bold", zorder=5))
            _p_halo(ax.text(0.97, 0.03, r"$\Delta\xi$ = " + lag(st["chirp"][j] * M), transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=F - 1.5, color="0.15", zorder=5))
            ax.grid(alpha=0.25, lw=0.4)
            ax.tick_params(labelsize=F - 2)
            if row == nrow - 1 or k + ncol >= K:
                ax.set_xlabel(r"$\lambda$ (nm)", fontsize=F - 1)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(r"$\xi$ ($\mu$m)", fontsize=F - 1)
        _save_paper(fig, out)


def paper_captions(cfg, outdir, names):
    """Suggested caption text (what the dark figures printed as titles and footers)."""
    M = cfg["M_um"]
    vis = cfg.get("vis_scale", 1.0)
    scale = (f"M = {fmt_len(M)} (R_S = {fmt_len(2 * M)}), b = {cfg['b'] / 2.0:.2f} R_S, start radius "
             f"{cfg['r_start'] / 2.0:g} R_S, packet rms size {fmt_len(cfg['packet_length_um'])} x "
             f"{fmt_len(cfg['packet_width_um'])}, spectrum {cfg['lam0']:g} +- {cfg['lam_sigma']:g} nm, "
             f"n = n_base(r) (A + B/lambda^2) with A = {cfg['A']:g}, B = {cfg['B']:g} nm^2, travel time from the "
             f"{'group' if cfg.get('group', True) else 'phase'} index.")
    vis_txt = (f" Next to the core the packets are drawn x{vis:.2g} their real size (offsets from the packet centre "
               f"magnified for visibility only)." if vis > 1.0 + 1e-9 else "")
    if cfg.get("r_edge") is not None:
        R = cfg["r_edge"]
        scale += (f" Device of radius {R:g} M ({R / 2:g} R_S) in vacuum (n = 1, no dispersion outside); inside, the "
                  f"index profile scaled to n = 1 at the edge for {cfg['lam0']:g} nm. The packet is created at t = 0 at "
                  f"r = {cfg['r_start']:g} M (in vacuum, not propagated in from infinity); its dispersion starts at the "
                  f"flat entrance face.")
        dev_txt = " Dashed circle: edge of the device; dotted line: flat entrance face where the dispersion starts."
    else:
        dev_txt = ""
    mode = cfg["mode"].replace("_", "-").title()
    text = {
        "overview": f"Optical {mode} analogue: wavepacket (one ray per point and wavelength) at the numbered "
                    "snapshots along the central ray: (a) 3-D view, (b) orbital plane seen from above. Grey disc: "
                    "absorbing core." + dev_txt + " Colour: vacuum wavelength of each ray." + vis_txt + " " + scale,
        "timeseries": "Size of the ray cloud against time: rms length sigma_L along the direction of travel, width "
                      "sigma_W across it in the orbital plane and height sigma_H out of the orbital plane; dotted "
                      "lines: the numbered snapshots. " + scale,
        "snapshots": "The packet at the numbered snapshots, each panel zoomed on the central ray (same viewing "
                     "angle as the overview; box half-width in physical units in each panel). Blue arrow: towards the "
                     "core; gold arrow: direction of travel; grey wireframe: 1-sigma covariance ellipsoid. Red-blue lag "
                     "Delta xi: separation along the motion between the "
                     "+2 sigma and -2 sigma wavelengths of the spectrum (positive: red ahead). Colour: vacuum "
                     "wavelength." + vis_txt + " " + scale,
        "dephasing": "Dephasing: position xi of every ray along the direction of travel (from the packet centre) "
                     "against its vacuum wavelength, at the numbered snapshots; dashed: linear fit, Delta xi = fitted "
                     "lag across +-2 sigma of the spectrum (blue light has the larger group index and falls behind). "
                     + scale,
    }
    with open(os.path.join(outdir, "paper_captions.txt"), "w") as fh:
        for key in names:
            fh.write(f"[{key}]\n{text[key]}\n\n")
    print("Saved", os.path.join(outdir, "paper_captions.txt"))


# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["schwarzschild", "kerr_newman"], default=MODE)
    p.add_argument("--bh-size", type=float, default=BH_SIZE_UM, help="M = GM/c^2 as a length [um]  (R_S = 2M)")
    p.add_argument("--b-over-rs", type=float, default=B_OVER_RS, help="impact parameter / R_S (same in GR and optical runs!)")
    p.add_argument("--b", type=float, default=None, help="alternative to --b-over-rs: impact parameter in units of M (= 2 b/R_S)")
    p.add_argument("--start-over-rs", type=float, default=START_OVER_RS, help="start radius / R_S")
    p.add_argument("--edge-over-rs", type=lambda s_: None if s_.lower() == "none" else float(s_), default=EDGE_OVER_RS,
                   help="radius of the optical device / R_S, vacuum outside (default %(default)s); 'none' = the "
                        "previous unbounded dispersive medium")
    p.add_argument("--packet-length", type=float, default=PACKET_LENGTH_UM, help="physical rms packet length [um]")
    p.add_argument("--packet-width", type=float, default=PACKET_WIDTH_UM, help="physical rms packet width [um]")
    p.add_argument("--diffraction", action="store_true",
                   help="give the rays the diffraction angle of a minimum-uncertainty packet: sigma_theta = lambda0/(4 pi sigma_perp)")
    p.add_argument("--gif-step", type=int, default=1, help="use every n-th frame in the GIF")
    p.add_argument("--gif-dpi", type=int, default=70)
    p.add_argument("--spin", type=float, default=KN_SPIN)
    p.add_argument("--charge", type=float, default=KN_CHARGE)
    p.add_argument("--A", type=float, default=CAUCHY_A)
    p.add_argument("--B", type=float, default=CAUCHY_B, help="Cauchy B in nm^2")
    p.add_argument("--phase", action="store_true", help="use the phase index n instead of the group index n_g for timing")
    p.add_argument("--lam0", type=float, default=LAMBDA_CENTER)
    p.add_argument("--lam-sigma", type=float, default=LAMBDA_SIGMA)
    p.add_argument("--range-sigma", type=float, default=LAMBDA_RANGE_SIGMA)
    p.add_argument("--n-wl", type=int, default=N_WAVELENGTHS, help="number of distinct wavelengths in the spectrum")
    p.add_argument("--uniform", action="store_true", help="uniform spectrum over 380-750 nm instead of Gaussian")
    p.add_argument("--n", type=int, default=N_RAYS, help="number of rays")
    p.add_argument("--vis-scale", type=float, default=None,
                   help="display-only magnification of the packet's offset from its own centre, used ONLY in the "
                        "panels that share the hole's frame (3D scene, orbital-plane view, GIF top-left); default: "
                        "auto so the packet is visible; pass 1 to see it at its true (possibly invisible) size")
    p.add_argument("--snapshots", type=int, default=N_SNAPSHOTS)
    p.add_argument("--frames", type=int, default=N_FRAMES)
    p.add_argument("--dt", type=float, default=DT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--gif", action="store_true")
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
                   help="actually stop the simulation at this time [M/c], instead of the automatic "
                        "absorption/return-based length (which is extended 10x past the return point so the "
                        "far-field panels can show the relaxation back to n=1). Every figure (overview, "
                        "snapshots, time series, GIF) is then built from this shorter run. "
                        "Default: automatic.")
    a = p.parse_args()

    b_over_rs = a.b / 2.0 if a.b is not None else a.b_over_rs
    cfg = dict(mode=a.mode, M_um=a.bh_size, b_over_rs=b_over_rs, start_over_rs=a.start_over_rs,
               packet_length_um=a.packet_length, packet_width_um=a.packet_width, diffraction=a.diffraction,
               edge_over_rs=a.edge_over_rs, spin=a.spin, charge=a.charge, A=a.A, B=a.B, group=not a.phase,
               lam0=a.lam0, lam_sigma=a.lam_sigma, range_sigma=a.range_sigma, n_wl=a.n_wl,
               gaussian=not a.uniform, n=a.n, vis_scale=a.vis_scale, t_max=a.t_max,
               frames=a.frames, dt=a.dt, seed=a.seed, size_axis=a.size_axis,
               colour_stretch=a.colour_stretch)
    derive_geometry(cfg)
    os.makedirs(a.outdir, exist_ok=True)

    obh = Device(OpticalBlackHoleDispersive(mode=a.mode, b_inf=cfg["b"], r_start=cfg["r_start"], p0_norm=P0_NORM,
                                            kn_spin=a.spin, kn_charge=a.charge, cauchy_a=a.A, cauchy_b=a.B), cfg)
    physical_setup(cfg, a.outdir, "optical")
    print(f"{a.mode} | b_inf = {cfg['b']:+.3f} M (b/R_S = {b_over_rs:+.3f}) | absorbing core r_sim = {obh.r_sim:.3f} M | "
          f"n = n_base (A + B/lambda^2), A = {a.A}, B = {a.B} nm^2 | timing: {'group' if cfg['group'] else 'phase'} index")
    y0 = obh.launch_y(cfg["b"])
    x0 = -np.sqrt(max(cfg["r_start"] ** 2 - y0 ** 2, 0.0))
    if obh.R is None:
        print(f"[setup] packet CREATED at t = 0 at r = {cfg['r_start']:g} M (x = {x0:.2f}, y = {y0:.2f} M) inside the "
              f"unbounded dispersive medium (EDGE_OVER_RS = None): it disperses from the first step; n < 1 far out")
    else:
        where = ("in VACUUM outside the device: it flies straight, undispersed, to the entrance face" if
                 cfg["r_start"] > obh.R else "INSIDE the device: it disperses from the first step")
        print(f"[setup] device of radius R = {obh.R:g} M ({obh.R / 2:g} R_S): vacuum (n = 1, no dispersion) for r > R; "
              f"inside n = q(r) (A + B/lambda^2) / {obh.G0:.4f}, q(R) = 1, q({P0_NORM:g} M) = "
              f"{float(obh.obh.n_base(P0_NORM)) / obh.nR:.3f}"
              + (f"; dispersion starts at the flat entrance face x = {obh.x_face:.2f} M" if obh.x_face is not None else ""))
        print(f"[setup] packet CREATED at t = 0 at r = {cfg['r_start']:g} M (x = {x0:.2f}, y = {y0:.3f} M: the central ray "
              f"is on the design orbit of impact parameter b = {cfg['b']:g} M), {where} -- not propagated in from infinity")

    res = run(cfg, obh)
    st = stats(res, cfg, obh)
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
    print(f"snapshot times: {np.round(res['times'][snaps], 1)} M/c | absorbed at the end: "
          f"{100 * st['frac_abs'][-1]:.1f} % | final red-blue lag: {st['chirp'][-1]:+.2f} M")

    if a.paper:
        if a.combine:
            paper_overview(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_overview_timeseries.png"),
                           timeseries=True)
        else:
            paper_overview(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_overview.png"))
            paper_timeseries(res, st, snaps, cfg, os.path.join(a.outdir, "optical_timeseries.png"))
        paper_snapshots(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_snapshots.png"))
        paper_dephasing(res, st, snaps, cfg, os.path.join(a.outdir, "optical_dephasing.png"))
        paper_captions(cfg, a.outdir, ["overview", "timeseries", "snapshots", "dephasing"])
    else:
        if a.combine:
            fig_overview_timeseries(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_overview_timeseries.png"))
        else:
            fig_overview(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_overview.png"))
            fig_timeseries(res, st, snaps, cfg, os.path.join(a.outdir, "optical_timeseries.png"))
        fig_snapshots(res, st, snaps, cfg, obh, os.path.join(a.outdir, "optical_snapshots.png"))
        fig_dephasing(res, st, snaps, cfg, os.path.join(a.outdir, "optical_dephasing.png"))
    if a.gif:
        make_gif(res, st, cfg, obh, os.path.join(a.outdir, "optical_wavepacket.gif"), every=a.gif_step, dpi=a.gif_dpi)


if __name__ == "__main__":
    main()