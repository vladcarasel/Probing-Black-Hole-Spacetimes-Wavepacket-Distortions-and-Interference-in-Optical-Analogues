#!/usr/bin/env python3
"""
coherent_wavepacket_3d.py -- 3-D coherent wavepacket around a Schwarzschild
black hole: exact GR geodesics (Task 1) versus the optical analogue of the
paper (Task 2).  Self-contained; run directly:

    python coherent_wavepacket_3d.py                 # both tasks, default resolution
    python coherent_wavepacket_3d.py --quick         # low-resolution preview
    python coherent_wavepacket_3d.py --only optical
    python coherent_wavepacket_3d.py --t-max 150     # follow the packet up to t* = 150 M (see T_MAX below)
    python coherent_wavepacket_3d.py --b-over-rs 7 --start-over-rs 25   # SAME geometry in both tasks

SIMULATED TIME SPAN (T_MAX, set at the top of the file or with --t-max)
------------------------------------------------------------------------
    T_MAX = None   the packet is reconstructed at the usual stations inside the lens region (r < 1.5 b, the
                   middle one at periapsis) -- exactly the behaviour of the previous version (same stations,
                   same boxes, same spectrum, same ray tracing).
    T_MAX = T      the packet is followed up to t* = T [units of M/c; 1 M/c = 8.34 fs for the 2.5 um device,
                   5.0 us for the 1.5 km hole].  t* is the clock printed on every station: the group time of the
                   550 nm carrier since launch, zero on the launch plane (GR: Schwarzschild coordinate time).
                   * T later than the lens region: the lens stations are kept and N_STATIONS_LATE more are added,
                     equally spaced in time; the last picture is exactly at t* = T.
                   * T inside the lens region (or before it): the stations are spread over the part of the path the
                     packet has covered by T (the one closest to periapsis is snapped to it if periapsis is
                     reached), the last one again exactly at t* = T.
                   The spectral line count is set by the largest box, so with late stations the lens-station
                   numbers can differ by ~0.5 % from a T_MAX = None run (finer spectral sampling).
                   The ray tracing itself stops shortly after T.  Every run prints a TIMELINE (lens region,
                   periapsis, out-of-plane focal line) to help choose T.  Past the lens region the packet keeps
                   stretching (and, in the medium, dispersing; the analogue's packet is 30-80 M wide in-plane by
                   t* = 150-200 M): large late boxes use a voxel of 1/3 of the shortest local wavelength
                   (--late-vox; RMS sizes within 0.6 % of the default voxel, ~3x less work), their ray lattice is
                   refined for the core of the packet (rays launched within 2.5 sigma), and a voxel budget
                   (--max-voxels) coarsens them further (to 2.6 voxels per wavelength) and then trims their in-plane
                   margins, with a printed note of what that costs.
    The out-of-plane ray family focuses on the symmetry axis (focal line, time printed in the timeline).  Rays
    that have crossed it get the -pi/2 Maslov (Gouy) phase, ray by ray; stations near it are flagged because ray
    optics is not valid at a caustic (diffraction sets the real width there).

EDGE OF THE OPTICAL BLACK HOLE (R_EDGE, GR_FLAT_OUTSIDE, NORMALIZATION; --r-edge, --[no-]gr-flat-outside,
--[no-]normalization)
-----------------------------------------------------------------------------------------
    R_EDGE = R     optical device of radius R: inside, the medium is exactly the previous one (same profile, same
                   normalisation n_eff(P0 = 6 M) = 1, same wavelengths, fringes and speeds); outside, it is uniform and
                   NOT dispersive, with the index the profile has at R for 550 nm (n_eff(R) (A + B/lambda0^2) = 0.835
                   for every colour, so rays enter without refraction).  The packet travels from the launch plane to R
                   undistorted and disperses only inside; with the default R = 30 M (15 R_S) the whole lens region
                   (r < 24 M) is inside.  The dispersive region starts at a FLAT entrance face, the plane
                   x = -sqrt(R^2 - b^2) where the central ray reaches R (incoming side), and ends at the sphere r = R
                   (outgoing side): the flat incoming front then enters it all at once, exactly as the packet created
                   there by NORMALIZATION = False (same stations to <= 1 %).  A spherical entrance would be reached ~1.3 M
                   later by the outer side of the packet than by its inner side and tilt the pulse by ~0.8 deg with
                   respect to its fringes.  Verified: 3-D pulse durations agree with the exact 1-D colour sum within
                   ~1 %; the two-table reconstruction used here agrees with the colour-by-colour loop (--per-colour)
                   to 1e-5.  (--p0 30 would normalise the index at the edge instead: n ~ 1.5-1.6 inside, wavelengths
                   in the medium 1.8x shorter -- fringes too fine to see at the default voxel and in print.)
    GR_FLAT_OUTSIDE = True   the GR counterpart: Schwarzschild for r < R, flat spacetime for r > R (mass switched off
                   smoothly over R +- 0.25 M).  E and L are conserved across R, so b and the orbit inside R are exactly
                   the Schwarzschild ones (periapsis 14.8864 M); a ray crossing R is bent by ~0.33 deg (coordinate
                   direction), 0.67 deg in and out, with a lensing effect on the packet ~15x weaker than the hole's.
                   False (default): Schwarzschild everywhere, as before.
    NORMALIZATION = False (--no-normalization)   no edge and no outer region: the packet is CREATED at r = R_EDGE in
                   both tasks (launch plane x = -sqrt(R_EDGE^2 - b^2), collimated, undispersed, central ray on the orbit
                   of impact parameter b) inside the full analogue medium (dispersive everywhere, the previous medium)
                   or the Schwarzschild spacetime, instead of being sent in from the start radius.  Times t* then
                   count from that creation.
    R_EDGE = None  the previous model: dispersive everywhere, n_eff(P0 = 6 M) = 1 (--norm / --p0), GR always curved;
                   reproduces the previous version's numbers exactly.

PHYSICS CHECK (this revision, against the other programs of the folder)
-----------------------------------------------------------------------
   index profile      n_eff(P) == Schwarzchild.refractive_index_schwarzschild(P, b_inf, n_at_P0=1, P0=6) to 1e-16;
                      analytic d ln n/dr == the numerical gradient used by ray_tracing_continuous_*.py,
                      wave_packet_2D.py and optical_wavepacket_3d.py to 2e-10;
   ray equation       same Fermat equation dU/ds = grad ln n - (U.grad ln n) U with RK4 + renormalisation as those
                      programs; time = integral of the group index n_eff (A + 3B/lam^2) ds, as TIME_MODEL="group"
                      of optical_wavepacket_3d.py; phase = integral of n_eff (A + B/lam^2) ds;
   central ray        optical (b = b_inf) and GR rays both follow the exact Schwarzschild orbit (orbit integral of
                      geodesics.py): |phi(r) - exact| < 1e-4 rad, periapsis to 1e-7 M; neighbouring analogue rays
                      follow the GR orbit of a hole of mass (b_inf/b)^2 M, as expected for this profile;
   launch             both engines calibrate the launch offset so the asymptotic impact parameter is exactly b
                      (Bouguer invariant / L/E), like gr_wavepacket_3d.py; the ray-cloud optical script
                      starts at y = b (0.1 % off at 30 R_S);
   amplitude          FIXED: the field is now built with the geometric-optics amplitude |psi| ~ 1/sqrt(J)
                      (J = ray-tube cross-section), i.e. intensity ~ ray density, the same weighting a ray cloud
                      (gr_wavepacket_3d.py / optical_wavepacket_3d.py) gives its photons.  The previous default summed rays with amplitude ~ 1/J
                      (intensity ~ 1/J^2); --legacy-amplitude restores it.  The Jacobian is now the cross-section
                      perpendicular to the packet and is also applied where the lattice needs no refinement.
                      Effect on the default stations: RMS sizes change by <= 1 % (GR <= 0.3 %).
   spectral sampling  FIXED: the line count now keeps the temporal alias replica of the WHOLE dispersed pulse out of
                      every box (70 -> 89 lines by default for the optical task); before, the replica's blue tail
                      leaked into S4/S5 and lengthened the pulse there by 2-3.5 %.  GR is unchanged (40 lines).
   GR pulse length    the GR "duration / launch" of 1.03-1.06 away from periapsis is NOT dispersion: in Schwarzschild
                      coordinates the phase fronts are tilted by 2-3 deg to the coordinate ray direction
                      (dx/dl = p - (2M/r)(n.p) n is not parallel to p).  With the tilt removed it is 1.000 +- 0.002;
                      both values are now printed and shown.
   old numbers        the previous default output is reproduced (to 3e-9) by --legacy-amplitude for GR, and by
                      --legacy-amplitude --n-lam 70 for the optical task.
   fringe spacing     every station now reports the measured fringe spacing along the ray (intensity-weighted phase
                      advance per voxel) next to the expected 2 pi / <omega n_phase>: GR 0.200 M (0.198 expected),
                      optical 0.24-0.26 M (n = n_eff (A + B/lam^2) = 0.84-0.89 there, < 1 with the P0 = 6
                      normalisation).  The GR stripes only LOOK wider in the pictures: the GR pulse is undispersed and
                      ~0.1 M long (a few cycles of a 250-850 nm spectrum), so its panel spans 0.9 M along the ray,
                      while the dispersed optical pulse fills 5-30 M; the stripes are in fact ~20 % narrower in GR.

WHAT CHANGED WITH RESPECT TO THE FIRST VERSION
---------------------------------------------------
1. Initial parameters, one block per task (see TASKS below; the defaults now give BOTH tasks the same
   geometry and spectrum):
       optical : M = 2.5 um (R_S = 5 um),    b/R_S = 8, start = 30 R_S, spectrum 550 +- 100 nm (+-3 sigma)
       GR      : M = 1.5e9 um (1.5 km),      b/R_S = 8, start = 30 R_S, spectrum 550 +- 100 nm
       both    : packet width 1.5 um, Cauchy A = 1.5, B = 5000 nm^2, index normalisation radius P0 = 6
   (the two ray-cloud companion scripts use b/R_S = 7 / 8, start 25 / 30 R_S and 100 / 40 nm; pass
   --b-over-rs / --start-over-rs / --lam-sigma-* to reproduce either).

2. Optical medium = the finite-n analogue of the paper (simplified Plebanski projection, Eq. 40)
       n(P, lambda) = n_eff(P) * (A + B/lambda^2),   n_eff(P) = sqrt[(1+2b^2/P^3)/(1+2b^2/P0^3)]
   normalised at P0 = 6 as in the repository code (n_eff(P0) = 1).  The old private normalisation
   ("n(infinity)=1 at the carrier colour") and the nm_per_M = 11000 visualisation compromise are gone:
   with M = 2.5 um the real wavelengths are used (lambda0 = 550 nm = 0.22 M).  --norm inf gives the
   paper's text normalisation n_eff(infinity) = 1 instead.  Ray paths do not depend on the choice.

3. Wave reconstruction (eikonal/Huygens superposition) is UNCHANGED in substance.  Because the
   multiplicative Cauchy law makes every colour follow the same ray, the spectral sum is done
   analytically once per station:  psi = sum_rays w * K(X-x) * F(tau),  F(tau)=sum_k a_k exp[i w_k(G_k tau - t*)].
   This is algebraically identical to the old colour-by-colour loop (--per-colour restores the loop
   and is used to verify the equivalence) but ~50-100x cheaper, which is what makes the real
   (broad, 250-850 nm) spectrum affordable.  Conventions were made consistent with the ray-cloud
   scripts: spectral and transverse Gaussians are defined on INTENSITY; and the number of spectral
   lines is chosen automatically so the temporal alias period (2 pi / d_omega) exceeds the box.

4. Numerics made robust for the real parameters (all verified, see the tests quoted below):
   - transverse boxes are sized per station from five pre-traced edge rays (lensing stretches the analogue's
     packet ~x3-5 in-plane; a box sized from the unlensed packet clipped it);
   - the ray lattice is refined adaptively per station and per axis (--refine only sets the launch spacing),
     otherwise the stretched ray map is sampled more coarsely than the deposition kernel and the field ripples;
   - the Gaussian deposition kernel low-passes short wavelengths (pulse 0.7-2.7% too long); it is compensated;
   - the along-ray extent of each box follows the analytic colour spread; temporal alias period > box (auto n_lam).
5. New diagnostics: pulse DURATION (length / local group speed) relative to the undispersed launch pulse, measured
   vs exact 1-D prediction (GR must give 1.00); arrival-front tilt instead of an axis angle.  In GR the plain 3-D
   value is 1.03-1.06 away from periapsis: the coordinate phase fronts are tilted by a few degrees with respect to
   the coordinate ray direction (a Schwarzschild-coordinate effect, zero at periapsis); with the tilt removed
   ("tilt-corr" / "3-D, tilt removed") it is 1.00 to <1 %.

TESTS RUN (single core): GR integrator vs exact deflection integral 21.056 vs 21.070 deg (b = 14 M); analogue with
b_inf = b reproduces it (21.056); collapsed spectral sum vs colour-by-colour loop 1e-4 (GR), 5e-5 (optical);
deposit + compensation on straight rays 5e-4; duration 3-D vs 1-D within 1%; d(alpha)/db analogue/GR = 3.00
(isotropic Eq. 34 index: 1.0004); in-plane stretch GR x1.59 vs analogue x2.76 (theory 1 + |a'|D: 1.57, 2.72).
RESOURCES (measured on a 2-core machine; the field building uses one thread per core, up to 8 -- --threads):
                                  numpy only      with numba (pip install numba)
   T_MAX = None (default)            3.4 min          1.4 min       (first version: 30 min)
   T_MAX = 200, 4 late stations     17 min            5.5 min       (previous version: hours for the optical task)
   peak memory: ~2 GB for T_MAX = None, ~4 GB with the late stations of T_MAX = 200 (--max-voxels sets the cap).
   Where the time goes and what was done about it: building the 3-D field = depositing every ray sample with a
   Gaussian kernel.  The deposition is now vectorised over the whole stencil and accumulated on a compact index
   that follows the thin, curved sheet of samples instead of the slab of the grid that contains it (2-3x per
   sample, same field to 1e-6), runs on several threads, and uses numba when installed (another ~4x); the field of
   each station is reduced to its pictures and moments as soon as it is built (memory no longer grows with the
   number of stations); steps that cannot reach a box are skipped with a per-axis test; and late stations get a
   coarser voxel/step and core-sized lattice refinement (see T_MAX above: ~3-5x fewer samples).
   --quick: ~1/5 of the time.  --norm inf makes the local wavelength 1.5x shorter in the medium: needs h <~ 0.012 M
   (the script warns).

SCALES.  Optical task: simulated at its true size.  GR task: a real 1.5 km hole with a 1.5 um packet
and a 550 nm wave (lambda/M = 3.7e-10, packet/M = 1e-9) cannot be put on any grid, and null geodesics
in vacuum are scale free, so the wave field is resolved at a SIMULATION scale (default: the optical
device's M = 2.5 um; --gr-sim-um) while M = 1.5e9 um is carried as bookkeeping (setup_*.json, titles).

KNOWN LIMITS (also printed at run time): diffraction is not modelled (ray optics), so the field is not valid AT a
caustic (the out-of-plane focal line; past it the rays carry the -pi/2 Maslov phase); the finite-n profile is exact
only for the ray with b = b_inf, so neighbouring rays are bent differently from GR (differential deflection 3x too
large; e.g. the inner edge of the packet reaches the focal line long before its centre) -- see the run output.

OUTPUTS (in --out): <task>_stations.png (one row per station: 3-D isosurfaces, Re psi in the orbital plane, |psi|
cross-section, key numbers; the row title gives station, role, r, t* and the physical time), <task>_overview.png
(3-D scene + the orbital plane seen from above, every station labelled with its t*), <task>_diagnostics.json.
With T_MAX = None, <task>_stations.png/.pdf is instead the PAPER figure: white, exactly PAPER_FIG_WIDTH_IN x
PAPER_FIG_HEIGHT_IN (default 7.0 x 4.4 in = full text width x upper half of a page), PAPER_FONT_PT (9 pt) text,
stations as columns and, as rows, the 3-D packet, Re psi in the orbital plane, the intensity |psi|^2 across the
motion and a small table (rms sizes sigma_L, sigma_W, sigma_H, pulse duration / launch).  Every row uses ONE scale for all the stations, so growth and shear
are seen directly.  The detailed dark figure is then written as <task>_stations_detail.png.

Needs: numpy, scipy, matplotlib (scikit-image optional, for smooth isosurfaces).
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    from skimage import measure
    HAS_SKIMAGE = True
except ImportError:
    measure = None
    HAS_SKIMAGE = False
    print("[warning] scikit-image not installed: isosurfaces drawn as point clouds "
          "(pip install scikit-image for smooth meshes)\n")

try:
    import numba                 # optional: compiles the field deposition, ~4x faster (conda/pip install numba)
    HAS_NUMBA = True
except ImportError:
    numba = None
    HAS_NUMBA = False


# =====================================================================
#  USER SETTINGS -- simulated time span
# =====================================================================
T_MAX = None            # None: stations inside the lens region only (previous behaviour, unchanged).
                        # A number: follow the packet up to t* = T_MAX [M/c] (group time of the 550 nm carrier since
                        #   launch; GR: coordinate time).  The last station is exactly at t* = T_MAX.  See the docstring.
                        #   The command line (--t-max) overrides this value.
N_STATIONS_LATE = 4     # with T_MAX after the lens region: extra stations, equally spaced in time, up to T_MAX

# =====================================================================
#  USER SETTINGS -- edge of the optical black hole and its GR counterpart
# =====================================================================
R_EDGE = 30.0           # [M] (= 15 R_S).  Optical black hole of radius R_EDGE: for r < R_EDGE the previous dispersive
                        #   analogue medium (unchanged, n_eff(6 M) = 1); for r > R_EDGE a UNIFORM, NOT dispersive medium
                        #   (index matched to the profile at R_EDGE for 550 nm), so the packet travels there undistorted.
                        #   Dispersion starts at a FLAT entrance face, the plane where the packet's central ray reaches
                        #   R_EDGE (x = -sqrt(R_EDGE^2 - b^2)), so the whole packet starts dispersing at once.
                        #   None: the previous model (dispersive everywhere, GR always curved).
                        #   Pick it between the lens region (1.5 b = 24 M) and the launch radius (30 R_S = 60 M).
GR_FLAT_OUTSIDE = False # GR counterpart of R_EDGE.  True: spacetime is FLAT for r > R_EDGE, so the packet propagates in
                        #   flat spacetime until it reaches R_EDGE (photon energy and angular momentum, hence the impact
                        #   parameter b, are conserved across it).  False: Schwarzschild everywhere.
NORMALIZATION = False    # True: the edge model above -- the packet is launched at the start radius (30 R_S = 60 M) and
                        #   travels through the uniform outer medium (GR: flat space if GR_FLAT_OUTSIDE) to R_EDGE.
                        # False: no edge and no outer region.  The packet is CREATED at r = R_EDGE, in BOTH tasks (on the
                        #   plane x = -sqrt(R_EDGE^2 - b^2), collimated and undispersed, central ray on the orbit of
                        #   impact parameter b), inside the full analogue medium / Schwarzschild spacetime -- it is not
                        #   brought in from far away.  GR_FLAT_OUTSIDE is then irrelevant.

# T_MAX = None: the *_stations figure is made for a paper (also saved as PDF), at its final printed size
PAPER_FIG_WIDTH_IN = 7.0     # full text width: 7.0 in for two-column journals (PRD, PRL, ...), ~6.3 in for A4 one-column
PAPER_FIG_HEIGHT_IN = 4.4    # upper half of the page (leaves room for the caption)
WHITE_BACKGROUND = True      # True: the other figures (*_overview, the detailed station figure) are white too;
                             #   False: those two in the previous dark style.  (The paper figure is always white.)
PAPER_MAX_FRINGES = 40       # Re psi panels: at most this many fringe periods across a panel; a longer (dispersed) pulse
                             #   is shown zoomed on its peak (only for holes much larger than the 2.5 um device, whose
                             #   wavelength in units of M is tiny: the fringes would merge into grey at print size)
PAPER_FONT_PT = 9.0          # main text size at the printed size [pt] (ticks / table 0.5-1.5 pt smaller); the margins
                             #   grow with it, so the panels get a little smaller.  7.5 = the previous, more compact figure


# =====================================================================
#  PART 0 -- physical set-up (copied from the companion scripts)
# =====================================================================
M = 1.0                                   # geometric units: G = c = M = 1
R_HORIZON = 2.0 * M
R_PHOTON = 3.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M
C_LIGHT = 2.99792458e8                    # m/s

# One block per task, exactly as found in optical_wavepacket_3d.py / gr_wavepacket_3d.py
TASKS = {
    "optical": dict(M_um=25,   b_over_rs=8.0, start_over_rs=30.0, lam_sigma_nm=100.0),
    "gr":      dict(M_um=1.5e10, b_over_rs=8.0, start_over_rs=30.0, lam_sigma_nm=100.0),
}
# Changing M_um: the voxel follows the wavelength in units of M (VOXELS_PER_LAMBDA0 below), so the fringes stay resolved
# at any size.  The GR wave field is resolved at the OPTICAL hole's scale (the "simulation scale": a real hole is
# 1e9 x larger than the packet, not representable; geodesics are scale free), so the GR M_um only sets the physical
# units (times, sizes in km).  A larger OPTICAL M_um costs more: the dispersed pulse keeps its length in units of M
# while the voxel shrinks (M_um = 25: ~4 min and ~4 GB instead of ~1 min; the box size is capped by --max-voxels).
PACKET_WIDTH_UM = 1.5         # rms width across the motion (both directions)
PACKET_LENGTH_UM = 3.75       # rms length of the ray-cloud scripts' packet -- bookkeeping ONLY (see below)
LAMBDA_CENTER_NM = 550.0
LAMBDA_RANGE_SIGMA = 3.0      # spectrum truncated at +-3 sigma (250-850 nm for sigma = 100 nm)
CAUCHY_A = 1.5
CAUCHY_B_NM2 = 5000.0         # nm^2, as in the paper and the rest of the repository code
P0_NORM = 6.0                 # index normalisation radius, n_eff(P0) = 1


def fmt_len(x_um):
    a = abs(x_um)
    if a == 0:
        return "0"
    for unit, f in (("km", 1e9), ("m", 1e6), ("mm", 1e3), ("\u00b5m", 1.0), ("nm", 1e-3), ("pm", 1e-6)):
        if a >= f:
            return f"{x_um / f:.3g} {unit}"
    return f"{x_um:.2g} \u00b5m"


def fmt_time(t_M, M_um):
    """Physical duration of t_M units of M/c for a hole of physical size M_um [um]."""
    sec = t_M * M_um * 1e-6 / C_LIGHT
    if sec == 0:
        return "0 s"
    for unit, f in (("s", 1.0), ("ms", 1e-3), ("\u00b5s", 1e-6), ("ns", 1e-9), ("ps", 1e-12), ("fs", 1e-15),
                    ("as", 1e-18)):
        if abs(sec) >= f:
            return f"{sec / f:.3g} {unit}"
    return f"{sec:.2g} s"


class Setup:
    """Everything derived from one task's physical set-up.  All lengths in `sim` units of M."""

    def __init__(self, engine, M_um, sim_M_um, b_over_rs, start_over_rs, packet_width_um,
                 lam0_nm, lam_sigma_nm, range_sigma):
        self.engine = engine
        self.M_um = float(M_um)                 # PHYSICAL size of the hole (bookkeeping)
        self.sim_M_um = float(sim_M_um)         # scale at which the wave field is resolved
        self.b_over_rs, self.start_over_rs = float(b_over_rs), float(start_over_rs)
        self.packet_width_um = float(packet_width_um)
        self.lam0_nm, self.lam_sigma_nm, self.range_sigma = float(lam0_nm), float(lam_sigma_nm), float(range_sigma)
        self.nm_per_M = 1000.0 * self.sim_M_um
        self.b = 2.0 * self.b_over_rs
        self.r_start = 2.0 * self.start_over_rs
        if self.b >= self.r_start:
            raise ValueError("|b| >= start radius: the packet does not start on a valid orbit")
        self.r_launch = float(np.sqrt(self.r_start ** 2 - self.b ** 2))   # launch plane x = -r_launch
        self.sigma_perp = self.packet_width_um / self.sim_M_um            # intensity rms width [M]
        self.lam0 = self.lam0_nm / self.nm_per_M
        self.lam_sigma = self.lam_sigma_nm / self.nm_per_M
        self.lam_lo = self.lam0 - self.range_sigma * self.lam_sigma
        self.lam_hi = self.lam0 + self.range_sigma * self.lam_sigma
        # Fourier-limited rms duration (= rms length at c = 1) of a pulse with this POWER spectrum
        self.fourier = self.lam0 ** 2 / (4.0 * np.pi * self.lam_sigma)

    def report(self):
        """Physical bookkeeping, same quantities (and warnings) as the companion scripts."""
        RS = 2.0 * self.M_um
        lam0_um = self.lam0_nm * 1e-3
        sig_th = lam0_um / (4.0 * np.pi * self.packet_width_um)
        path_um = 2.0 * self.r_start * self.M_um
        spread_um = sig_th * path_um
        l_four_um = lam0_um ** 2 / (4.0 * np.pi * self.lam_sigma_nm * 1e-3)
        s = dict(task=self.engine, M_um=self.M_um, R_S_um=RS, sim_M_um=self.sim_M_um,
                 b_over_RS=self.b_over_rs, b_um=self.b * self.M_um, start_over_RS=self.start_over_rs,
                 packet_width_um=self.packet_width_um, packet_width_over_RS=self.packet_width_um / RS,
                 lambda0_nm=self.lam0_nm, lambda0_over_RS=lam0_um / RS,
                 lambda_sigma_nm=self.lam_sigma_nm, fourier_length_um=l_four_um,
                 sim_lambda0_over_M=self.lam0, sim_packet_width_over_M=self.sigma_perp,
                 diffraction_angle_rad=sig_th, diffraction_spread_um=spread_um,
                 diffraction_spread_over_width=spread_um / self.packet_width_um)
        tag = self.engine.upper()
        print(f"[{tag}] physical: M = {fmt_len(self.M_um)} (R_S = {fmt_len(RS)}) | b = {self.b_over_rs:g} R_S = "
              f"{fmt_len(self.b * self.M_um)} | start = {self.start_over_rs:g} R_S | packet width {fmt_len(self.packet_width_um)}"
              f" = {s['packet_width_over_RS']:.3g} R_S | lambda0/R_S = {s['lambda0_over_RS']:.3g}")
        if abs(self.sim_M_um - self.M_um) > 1e-12 * self.M_um:
            print(f"[{tag}] wave field is resolved at SIMULATION scale M_sim = {fmt_len(self.sim_M_um)}: lambda0 = "
                  f"{self.lam0:.4g} M, packet sigma_perp = {self.sigma_perp:.4g} M.  (physical lambda0/M would be "
                  f"{lam0_um / self.M_um:.2g}: not representable; geodesics are scale free, see module docstring)")
        else:
            print(f"[{tag}] simulated at true scale: lambda0 = {self.lam0:.4g} M, packet sigma_perp = {self.sigma_perp:.4g} M, "
                  f"spectrum {self.lam_lo * self.nm_per_M:.0f}-{self.lam_hi * self.nm_per_M:.0f} nm")
        print(f"[{tag}] coherent packet: rms length is set by the spectrum (Fourier limit {fmt_len(l_four_um)}); the "
              f"ray-cloud scripts' {fmt_len(PACKET_LENGTH_UM)} is a free parameter there and is NOT imposed here")
        print(f"[{tag}] diffraction NOT modelled: a {fmt_len(self.packet_width_um)} packet at {self.lam0_nm:g} nm spreads by "
              f"~{sig_th * 1e3:.1f} mrad = {fmt_len(spread_um)} over the {fmt_len(path_um)} path "
              f"({s['diffraction_spread_over_width']:.2g} x its width)"
              + ("  -> transverse sizes below are the pure-ray values and UNDERESTIMATE the spreading"
                 if spread_um > 0.3 * self.packet_width_um else ""))
        if s["lambda0_over_RS"] > 0.2:
            print(f"[{tag}] WARNING: lambda0/R_S = {s['lambda0_over_RS']:.2f}: ray optics is not accurate")
        return s


# =====================================================================
#  PART 1 -- ray integrators
# =====================================================================
#  1a. Exact Schwarzschild null geodesics, Hamiltonian form in Cartesian-ised coordinates x^i = r n^i
#      g_ij = delta_ij + 2M/(r-2M) n_i n_j,  g_tt = -(1-2M/r)   (verified against the exact deflection
#      integral: 21.056 deg vs 21.070 deg at b = 14 M, the residue being the finite launch radius).

def gr_derivs(X, P):
    r = np.sqrt(np.einsum("ij,ij->i", X, X))
    nhat = X / r[:, None]
    f = 1.0 - 2.0 * M / r
    u = np.einsum("ij,ij->i", nhat, P)
    dX = P - ((2.0 * M / r) * u)[:, None] * nhat
    dP = -(M / r ** 2)[:, None] * (((1.0 / f ** 2) + 3.0 * u ** 2)[:, None] * nhat - 2.0 * u[:, None] * P)
    return dX, dP, 1.0 / f


def gr_null_momentum(X, D):
    """Covariant momentum of unit coordinate direction D at X, normalised so H = 0 and E = 1."""
    r = np.sqrt(np.einsum("ij,ij->i", X, X))
    f = 1.0 - 2.0 * M / r
    nd = np.einsum("ij,ij->i", X / r[:, None], D)
    s = 1.0 / np.sqrt(f * (1.0 - (2.0 * M / r) * nd ** 2))
    return s[:, None] * D


BOUNDARY_HALF_WIDTH = 0.25   # [M] the switch at R_EDGE is smooth (C2) over R_EDGE +- this: ray integrators stay exact


def _switch(r, R, w=BOUNDARY_HALF_WIDTH):
    """S(r) = 1 for r <= R - w, 0 for r >= R + w, C2 quintic in between.  Returns (S, dS/dr)."""
    x = np.clip((np.asarray(r, float) - (R - w)) / (2.0 * w), 0.0, 1.0)
    return 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x), -30.0 * x ** 2 * (1.0 - x) ** 2 / (2.0 * w)


class Schwarzschild:
    """
    The GR spacetime of TASK 1: Schwarzschild of mass M, or (flat_outside = R, GR_FLAT_OUTSIDE) Schwarzschild for
    r < R and FLAT for r > R -- the counterpart of the optical device's edge.  The mass is switched off smoothly
    over R +- BOUNDARY_HALF_WIDTH: M(r) = M S(r).  The metric stays static and spherically symmetric, so the photon
    energy E and angular momentum L (hence b = L/E) are exactly conserved across the switch; inside R the orbit is
    the Schwarzschild orbit with that b, outside it is a straight line with the same impact parameter (a ray crossing
    R is refracted by <~ 0.3 deg, a lens of focal length ~600 M, negligible next to the hole's).
    Coordinates as in 1a; r = |x| is the areal radius in both regions.  flat_outside = None: exactly 1a.
    """

    def __init__(self, flat_outside=None, w=BOUNDARY_HALF_WIDTH):
        self.R = None if flat_outside is None else float(flat_outside)
        self.w = float(w)

    def mu(self, r):
        """2 M(r) / r and its r-derivative."""
        r = np.asarray(r, float)
        if self.R is None:
            return 2.0 * M / r, -2.0 * M / r ** 2
        s, ds = _switch(r, self.R, self.w)
        return 2.0 * M * s / r, 2.0 * M * (ds / r - s / r ** 2)

    def derivs(self, X, P):
        if self.R is None:
            return gr_derivs(X, P)
        r = np.sqrt(np.einsum("ij,ij->i", X, X))
        nhat = X / r[:, None]
        mu, dmu = self.mu(r)
        f = 1.0 - mu
        u = np.einsum("ij,ij->i", nhat, P)
        dX = P - (mu * u)[:, None] * nhat
        # H = (1/2)[-1/f + p^2 - mu (n.p)^2],  dP = -dH/dx
        dP = (0.5 * dmu * (1.0 / f ** 2 + u ** 2))[:, None] * nhat + (mu * u / r)[:, None] * (P - u[:, None] * nhat)
        return dX, dP, 1.0 / f

    def null_momentum(self, X, D):
        if self.R is None:
            return gr_null_momentum(X, D)
        r = np.sqrt(np.einsum("ij,ij->i", X, X))
        mu = self.mu(r)[0]
        nd = np.einsum("ij,ij->i", X / r[:, None], D)
        return (1.0 / np.sqrt((1.0 - mu) * (1.0 - mu * nd ** 2)))[:, None] * D

    def index(self, r, nd2):
        """|p| / E of a photon at radius r moving at direction cosine^2 nd2 to the radial direction (coordinate
        wavenumber per unit omega; also the launch-offset calibration factor)."""
        if self.R is None:
            f = 1.0 - 2.0 * M / r
            return 1.0 / np.sqrt(f * (1.0 - (2.0 * M / r) * nd2))
        mu = self.mu(r)[0]
        return 1.0 / np.sqrt((1.0 - mu) * (1.0 - mu * nd2))


# 1b. The finite-n optical analogue of the paper ---------------------------------------------
#
#  Simplified Plebanski projection, Eq. (40):  n(P) = b_inf sqrt(b_inf^-2 + 2 P^-3) = sqrt(1 + 2 b_inf^2/P^3)
#  finite at the horizon, -> 1 at infinity.  Wavepacket section of the paper / repository code:
#      n(P, lambda) = n_eff(P) * (A + B/lambda^2),     n_eff(P0) = 1  (P0 = 6)
#  (Figs 45-47 of the paper show n(r=6M, 550 nm) = A+B/lambda0^2 = 1.52, i.e. normalisation at P0,
#  not the n_eff(infinity)=1 of Eq. 32.)  A, B are position independent, so grad ln n = grad ln n_eff:
#  all colours follow ONE ray and differ only in phase time  T_ph = G(lambda) tau  and group time
#  T_g = G_g(lambda) tau,   tau = integral of n_eff ds,  G = A + B/lambda^2,  G_g = A + 3B/lambda^2.
#
#  Caveat inherited from the paper: b_inf is a PARAMETER of the profile.  Only the ray with
#  b = b_inf follows the Schwarzschild geodesic exactly; a ray with b != b_inf follows the orbit of a
#  hole of mass (b_inf/b)^2 M.  Fine for the central ray, wrong for the packet's shear/focusing.

#  DEVICE EDGE (R_EDGE, r_device below).  Inside, the profile is unchanged, q(P) = N(P)/N(P0); outside, the medium
#  is uniform and non-dispersive with the index the profile has at R for the carrier, q(R) G0, G0 = A + B/lambda0^2:
#      n(P, lambda) = n_eff(P) [G0 + S(P) (G(lambda) - G0)],   n_eff = q(R) + S(P) (q(P) - q(R)),
#  S = 1 inside, 0 outside (smooth C2 switch over R +- BOUNDARY_HALF_WIDTH).  Inside, the orbit is still the
#  Schwarzschild orbit (a constant factor does not bend rays); outside, rays are straight.  Phase and group times:
#      T_ph,k = G0 tau + (G_k - G0) tau_d,   T_g,k = G0 tau + (Gg_k - G0) tau_d,
#      tau = integral n_eff ds,   tau_d = integral S n_eff ds  (the DISPERSIVE optical length).
#  As before every colour is traced along the same ray: this neglects the colour-dependent refraction where the
#  dispersion switches on (relative index step |G_k - G0|/G0 <= 0.5 % over 450-650 nm, i.e. impact parameters
#  shifted by <= 0.08 M, against a 0.6 M wide packet).

class FiniteIndexAnalogue:
    def __init__(self, b_inf, A=CAUCHY_A, B_nm2=CAUCHY_B_NM2, nm_per_M=2500.0, p0_norm=P0_NORM,
                 r_stop=R_HORIZON, r_device=None, lam0=None, w=BOUNDARY_HALF_WIDTH):
        self.b = float(b_inf)
        self.A = float(A)
        self.B_sim = float(B_nm2) / float(nm_per_M) ** 2          # B in M^2
        self.R = None if r_device is None else float(r_device)
        self.w = float(w)
        self.p0 = None if (p0_norm is None or not np.isfinite(p0_norm)) else float(p0_norm)
        self.r_stop = float(r_stop)
        self.n_ref = 1.0 if self.p0 is None else float(self.N(self.p0))
        # n_eff of the uniform outer medium (= the profile's value at the edge)
        self.n_out = None if self.R is None else float(self.N(self.R) / self.n_ref)
        # flat ENTRANCE FACE of the dispersive region: the plane x = -sqrt(R^2 - b^2) where the incoming packet's central
        # ray reaches the edge (the plane on which NORMALIZATION = False creates the packet).  On the incoming side
        # (x < 0) the medium is dispersive beyond that plane, on the outgoing side inside r < R.  With a spherical
        # entrance the flat incoming front would reach the dispersive region ~1.3 M earlier on its inner side than on
        # its outer side, and the pulse would come out tilted with respect to its fringes (~0.8 deg).
        self.x_face = (-float(np.sqrt(self.R ** 2 - self.b ** 2))
                       if (self.R is not None and self.R > self.b) else None)
        self.G0 = float(self.G(lam0)) if lam0 is not None else None       # outside index (device)
        self.Gg0 = float(self.Gg(lam0)) if lam0 is not None else None     # carrier group factor

    def N(self, r):
        """Index relative to the far field, sqrt(1+2b^2/r^3): the quantity that fixes the ray orbit."""
        return np.sqrt(1.0 + 2.0 * self.b ** 2 / np.asarray(r, float) ** 3)

    def dlnN_dr(self, r):
        r = np.asarray(r, float)
        return -3.0 * self.b ** 2 * r ** -4 / (1.0 + 2.0 * self.b ** 2 / r ** 3)

    def S(self, r):
        """Dispersion switch (1 inside the device, 0 outside) and its derivative; (1, 0) without a device edge."""
        if self.R is None:
            r = np.asarray(r, float)
            return np.ones_like(r), np.zeros_like(r)
        return _switch(r, self.R, self.w)

    def n_eff(self, r):
        if self.R is None:
            return self.N(r) / self.n_ref
        s = self.S(r)[0]
        return self.n_out + s * (self.N(r) / self.n_ref - self.n_out)

    def dlnn_dr(self, r):
        if self.R is None:
            return self.dlnN_dr(r)
        r = np.asarray(r, float)
        s, ds = self.S(r)
        q = self.N(r) / self.n_ref
        return (ds * (q - self.n_out) + s * q * self.dlnN_dr(r)) / (self.n_out + s * (q - self.n_out))

    def disp(self, X, grow=0.0):
        """Dispersion switch at position(s) X: 1 in the dispersive region (after the entrance face on the incoming
        side x < 0, inside r < R on the outgoing side), 0 outside; smooth over +- BOUNDARY_HALF_WIDTH.  grow > 0
        enlarges the region by `grow` (used to give the pulse tables a margin)."""
        X = np.asarray(X, float)
        if self.R is None:
            return np.ones(X.shape[:-1])
        s_r = _switch(np.linalg.norm(X, axis=-1), self.R + grow, self.w)[0]
        if self.x_face is None:
            return s_r
        x = X[..., 0]
        s_f = 1.0 - _switch(x, self.x_face - grow, self.w)[0]
        return np.where(x < 0.0, s_f, s_r)

    def inside(self, X):
        """Is the point X in the dispersive region?"""
        return True if self.R is None else bool(float(self.disp(np.asarray(X, float)[None, :])[0]) > 0.5)

    def launch_factor(self, r):
        """Asymptotic impact parameter per unit launch offset (Bouguer invariant / far-field orbit equivalence)."""
        if self.R is None:
            return self.N(r)
        return self.n_ref * self.n_eff(r)

    def group_time(self, tau, tau_d):
        """Carrier (lambda0) group time from the two optical lengths."""
        if self.R is None:
            return self.Gg0 * np.asarray(tau, float)
        return self.G0 * np.asarray(tau, float) + (self.Gg0 - self.G0) * np.asarray(tau_d, float)

    def tau_d_from(self, tau, tg):
        """Inverse of group_time for tau_d (central-ray arrays carry tau and t*)."""
        if self.R is None or abs(self.Gg0 - self.G0) < 1e-15:
            return np.asarray(tau, float)
        return (np.asarray(tg, float) - self.G0 * np.asarray(tau, float)) / (self.Gg0 - self.G0)

    def G(self, lam):
        return self.A + self.B_sim / np.asarray(lam, float) ** 2

    def Gg(self, lam):
        return self.A + 3.0 * self.B_sim / np.asarray(lam, float) ** 2

    def grad_ln_n(self, X):
        r = np.sqrt(np.einsum("ij,ij->i", X, X))
        return (self.dlnn_dr(r) / r)[:, None] * X, self.n_eff(r), r


# 1c. Vectorised RK4 integrators ----------------------------------------------------------------

def _step_size(X, rmin, centres, radius, ds_near, ds_mid, ds_far, r_mid):
    """Fine steps inside a station sphere, medium steps in the strong-field zone, coarse far away."""
    if centres is not None:
        d = X[None, :, :] - centres[:, None, :]
        rad = np.reshape(radius, (-1, 1))                 # one radius for all stations, or one per station
        near = np.einsum("kij,kij->ki", d, d) < (rad + 0.15) ** 2
        if np.ndim(ds_near) == 0:
            if np.any(near):
                return ds_near
        else:                                             # one fine step per station (coarser for coarse late boxes)
            k = np.flatnonzero(near.any(axis=1))
            if k.size:
                return float(np.min(np.asarray(ds_near)[k]))
    if rmin < r_mid:
        return ds_mid
    return min(ds_far, ds_mid * max(1.0, rmin / r_mid))


def _inside_any(X, centres, radius):
    if centres is None:
        return True
    d = X[None, :, :] - centres[:, None, :]
    rad = np.reshape(radius, (-1, 1))
    return bool(np.any(np.einsum("kij,kij->ki", d, d) < rad * rad))


def _band_step(h, r, R, w):
    """Refine the step while any live ray is within reach of the switch at R (it is resolved by >= 16 steps)."""
    if R is not None and np.any(np.abs(r - R) < w + h):
        return min(h, w / 8.0)
    return h


def trace_gr_bundle(X0, D0, record_centres=None, record_radius=2.0, ds_fine=0.02, ds_mid=None,
                    ds_far=0.25, r_fine=14.0, r_stop=2.0005, r_exit=40.0, max_steps=600000, t_stop=None,
                    spacetime=None):
    """RK4 integration of a whole bundle of null geodesics; returns positions, coordinate times.
    Stops when every live ray is outgoing beyond r_exit or (t_stop given) has coordinate time >= t_stop.
    spacetime: a Schwarzschild instance (None = plain Schwarzschild, 1a)."""
    sp = spacetime if spacetime is not None else Schwarzschild()
    derivs = sp.derivs
    X = np.array(X0, dtype=float)
    P = sp.null_momentum(X, np.array(D0, dtype=float))
    T = np.zeros(len(X))
    alive = np.ones(len(X), bool)
    rec_X, rec_T = [], []
    centres = None if record_centres is None else np.asarray(record_centres, float)
    for _ in range(max_steps):
        r = np.linalg.norm(X, axis=1)
        alive &= ~(r < r_stop)
        if not alive.any():
            break
        outward = np.einsum("ij,ij->i", X, P) > 0
        if np.all((r > r_exit) & outward | ~alive):
            break
        if t_stop is not None and np.all((T >= t_stop) | ~alive):
            break
        h = _step_size(X[alive], r[alive].min(), centres, record_radius, ds_fine, ds_mid or ds_fine, ds_far, r_fine)
        h = _band_step(h, r[alive], sp.R, sp.w)
        Xa, Pa = X[alive], P[alive]
        k1X, k1P, k1t = derivs(Xa, Pa)
        k2X, k2P, k2t = derivs(Xa + 0.5 * h * k1X, Pa + 0.5 * h * k1P)
        k3X, k3P, k3t = derivs(Xa + 0.5 * h * k2X, Pa + 0.5 * h * k2P)
        k4X, k4P, k4t = derivs(Xa + h * k3X, Pa + h * k3P)
        X[alive] = Xa + (h / 6.0) * (k1X + 2 * k2X + 2 * k3X + k4X)
        P[alive] = Pa + (h / 6.0) * (k1P + 2 * k2P + 2 * k3P + k4P)
        T[alive] += (h / 6.0) * (k1t + 2 * k2t + 2 * k3t + k4t)
        if _inside_any(X[alive], centres, record_radius):
            rec_X.append(np.where(alive[:, None], X, np.nan).astype(np.float32))
            rec_T.append(np.where(alive, T, np.nan))
    if not rec_X:
        n = len(X)
        return np.zeros((0, n, 3), np.float32), np.zeros((0, n)), np.zeros((0, n)), alive
    Tp = np.asarray(rec_T)
    return np.asarray(rec_X), Tp, Tp.copy(), alive


def trace_optical_bundle(medium, X0, D0, G=1.0, Gg=1.0, record_centres=None, record_radius=2.0,
                         ds_fine=0.02, ds_mid=None, ds_far=0.25, r_fine=14.0, r_exit=40.0,
                         max_steps=600000, t_stop=None):
    """
    Continuous ray tracing (Fermat):
        dX/ds = U,   dU/ds = grad ln n - (U . grad ln n) U,   dT_ph/ds = G n_eff,   dT_g/ds = Gg n_eff.
    With G = Gg = 1 the returned 'times' are tau = integral n_eff ds (colour independent); a colour
    with Cauchy factors (G, Gg) has T_ph = G tau and T_g = Gg tau exactly (per-colour mode checks this).
    Same equation, index and RK4 + renormalisation as ray_tracing_continuous_*.py / optical_wavepacket_3d.py
    (there parametrised by time, dt = n_g ds: the spatial path is identical).
    Stops when every live ray is outgoing beyond r_exit or (t_stop given, in units of tau) has tau >= t_stop.
    With a device edge (medium.R set) G and Gg are not used: the two returned 'time' arrays are tau and the
    dispersive optical length tau_d = integral S n_eff ds, from which every colour's phase and group times follow
    (see 1b: T_ph,k = G0 tau + (G_k - G0) tau_d).
    """
    device = getattr(medium, "R", None) is not None
    X = np.array(X0, dtype=float)
    U = np.array(D0, dtype=float)
    U /= np.linalg.norm(U, axis=1)[:, None]
    Tp = np.zeros(len(X))
    Tg = np.zeros(len(X))
    alive = np.ones(len(X), bool)
    rec_X, rec_P, rec_G = [], [], []
    centres = None if record_centres is None else np.asarray(record_centres, float)

    def deriv(Xa, Ua):
        gl, n, r = medium.grad_ln_n(Xa)
        dU = gl - np.einsum("ij,ij->i", Ua, gl)[:, None] * Ua
        if device:
            return Ua, dU, n, medium.disp(Xa) * n
        return Ua, dU, G * n, Gg * n

    for _ in range(max_steps):
        r = np.linalg.norm(X, axis=1)
        alive &= ~(r < medium.r_stop)
        if not alive.any():
            break
        outward = np.einsum("ij,ij->i", X, U) > 0
        if np.all((r > r_exit) & outward | ~alive):
            break
        if t_stop is not None and np.all((Tp >= (1.0 if device else G) * t_stop) | ~alive):
            break
        h = _step_size(X[alive], r[alive].min(), centres, record_radius, ds_fine, ds_mid or ds_fine, ds_far, r_fine)
        if device:
            h = _band_step(h, r[alive], medium.R, medium.w)
            if medium.x_face is not None:                      # resolve the switch at the entrance face as well
                h = _band_step(h, X[alive, 0], medium.x_face, medium.w)
        Xa, Ua = X[alive], U[alive]
        k1X, k1U, n1, g1 = deriv(Xa, Ua)
        k2X, k2U, n2, g2 = deriv(Xa + 0.5 * h * k1X, Ua + 0.5 * h * k1U)
        k3X, k3U, n3, g3 = deriv(Xa + 0.5 * h * k2X, Ua + 0.5 * h * k2U)
        k4X, k4U, n4, g4 = deriv(Xa + h * k3X, Ua + h * k3U)
        X[alive] = Xa + (h / 6.0) * (k1X + 2 * k2X + 2 * k3X + k4X)
        Un = Ua + (h / 6.0) * (k1U + 2 * k2U + 2 * k3U + k4U)
        U[alive] = Un / np.linalg.norm(Un, axis=1)[:, None]
        Tp[alive] += (h / 6.0) * (n1 + 2 * n2 + 2 * n3 + n4)
        Tg[alive] += (h / 6.0) * (g1 + 2 * g2 + 2 * g3 + g4)
        if _inside_any(X[alive], centres, record_radius):
            rec_X.append(np.where(alive[:, None], X, np.nan).astype(np.float32))
            rec_P.append(np.where(alive, Tp, np.nan))
            rec_G.append(np.where(alive, Tg, np.nan))
    if not rec_X:
        n = len(X)
        return np.zeros((0, n, 3), np.float32), np.zeros((0, n)), np.zeros((0, n)), alive
    return np.asarray(rec_X), np.asarray(rec_P), np.asarray(rec_G), alive


# 1d. Bundle construction -------------------------------------------------------------------------

def transverse_lattice(sigma, n_sigma, spacing):
    k = int(np.ceil(n_sigma * sigma / spacing))
    g = np.arange(-k, k + 1) * spacing
    return g, g, spacing


_ZOOM_MATRICES = {}


def _zoom_matrix(n_in, f):
    """The linear map of scipy.ndimage.zoom(order=3, mode='nearest') on a 1-D array of length n_in, as a matrix."""
    key = (int(n_in), float(f))
    if key not in _ZOOM_MATRICES:
        from scipy.ndimage import zoom
        eye = np.eye(n_in)
        _ZOOM_MATRICES[key] = np.stack([zoom(eye[i], f, order=3, mode="nearest") for i in range(n_in)], axis=1)
    return _ZOOM_MATRICES[key]


def refine_lattice(arr, f_eta, f_zeta):
    """
    Cubic upsampling of a (n_steps, ny, nz, ...) ray-map field, separate factors along the two lattice axes.
    Same cubic B-spline interpolation as scipy.ndimage.zoom(order=3, mode='nearest') (identical to 1e-15), applied
    as two small matrix products along the lattice axes only -- ~50x faster than zooming the 4-D array.
    """
    if f_eta == 1 and f_zeta == 1:
        return arr
    a = np.asarray(arr, np.float64)
    out = np.einsum("ai,sij...->saj...", _zoom_matrix(a.shape[1], f_eta), a, optimize=True)
    return np.einsum("bj,saj...->sab...", _zoom_matrix(a.shape[2], f_zeta), out, optimize=True)


def _calibrate_offsets(rho_target, r_launch, engine, medium=None):
    """
    A ray launched from the plane x = -R at perpendicular distance rho does not have asymptotic impact
    parameter rho.  GR: b = rho / sqrt(f (1 - 2M nd^2/r)).  Medium: Bouguer invariant, b = N(r) rho
    with N the index relative to the far field.  Invert, so both engines are fed the same packet.
    """
    rho = np.array(rho_target, float)
    for _ in range(60):
        r = np.hypot(r_launch, rho)
        if engine == "gr":
            sp = medium if isinstance(medium, Schwarzschild) else Schwarzschild()
            fac = sp.index(r, (r_launch / r) ** 2)
        else:
            fac = medium.launch_factor(r)
        new = np.asarray(rho_target, float) / fac
        if np.max(np.abs(new - rho)) < 1e-13:
            rho = new
            break
        rho = new
    return rho


def make_bundle(b0, sigma_perp, r_launch, n_sigma, spacing, engine="gr", medium=None):
    """
    Collimated 3-D packet from -x with impact parameter b0.  Rays start on the plane x = -r_launch
    (the phase front of the incoming wave), offset by eta (in the orbital plane) and zeta (out of it),
    calibrated so (b0+eta, zeta) is the asymptotic impact-parameter vector.
    AMPLITUDE weight exp(-rho^2 / (4 sigma^2)):  the INTENSITY then has rms width sigma_perp, the same
    definition as the ray-cloud scripts (the old code used rho^2/(2 sigma^2), i.e. sigma/sqrt2 in intensity).
    """
    ge, gz, sp = transverse_lattice(sigma_perp, n_sigma, spacing)
    eta, zeta = np.meshgrid(ge, gz, indexing="ij")
    shape = eta.shape
    eta, zeta = eta.ravel(), zeta.ravel()
    by, bz = b0 + eta, zeta
    rho_t = np.hypot(by, bz)
    rho = _calibrate_offsets(rho_t, r_launch, engine, medium)
    scale = np.where(rho_t > 0, rho / np.maximum(rho_t, 1e-30), 1.0)
    N = len(eta)
    X0 = np.column_stack([np.full(N, -r_launch), by * scale, bz * scale])
    D0 = np.tile(np.array([1.0, 0.0, 0.0]), (N, 1))
    w = np.exp(-(eta ** 2 + zeta ** 2) / (4.0 * sigma_perp ** 2)) * sp ** 2
    return dict(X0=X0, D0=D0, w=w, eta=eta, zeta=zeta, shape=shape, spacing=sp, sigma=sigma_perp)


# =====================================================================
#  PART 2 -- spectrum, station planning, reconstruction of the packet
# =====================================================================
#
#  Eikonal (Huygens) superposition.  A ray labelled by its launch offset (eta, zeta) carries at every
#  sampled point a position x(s) and, for colour k, a phase time T_ph,k(s).  The field at the
#  observation instant t* is
#      psi(X) = sum_k a_k  sum_rays w * INT ds  K_sigma(X - x(s)) exp[ i w_k ( T_ph,k(s) - t* ) ] .
#  Because T_ph,k = G_k tau(s) with the SAME ray for every colour (spatially uniform Cauchy law, and
#  GR is achromatic with G = 1) the colour sum factorises exactly:
#      psi(X) = sum_rays w * INT ds K_sigma(X - x(s)) F(tau(s)),   F(tau) = sum_k a_k exp[ i w_k (G_k tau - t*) ].
#  F(tau) is the dispersed pulse itself; it is tabulated once per station.  The temporal envelope, its
#  elongation and chirp, and the curvature of the fringes all still emerge from the coherent spectral sum.

def gaussian_spectrum(lam0, sigma, n_lam, range_sigma):
    """
    Lines uniform in angular frequency over lam0 +- range_sigma*sigma (uniform omega spacing pushes the
    temporal replica 2 pi/d_omega as far away as possible).  The POWER per unit wavelength is Gaussian
    with rms sigma (as for the photon cloud of the ray scripts); per uniform-omega line this is
    P_k ~ exp[-(lam-lam0)^2/2 sigma^2] * lam^2  (Jacobian |d lam/d omega| ~ lam^2).  Amplitude = sqrt(P).
    """
    lam_lo, lam_hi = lam0 - range_sigma * sigma, lam0 + range_sigma * sigma
    w = np.linspace(2 * np.pi / lam_hi, 2 * np.pi / lam_lo, n_lam)
    lam = 2.0 * np.pi / w
    P = np.exp(-0.5 * ((lam - lam0) / sigma) ** 2) * lam ** 2
    a = np.sqrt(P)
    return lam, a / a.sum()


def alias_period(lam):
    """Replica spacing (in time, = length at c = 1) of a discretely sampled spectrum."""
    w = 2.0 * np.pi / lam
    return 2.0 * np.pi / np.abs(np.diff(w)).max()


def kernel_gain(omega, n_ph, sigma_k, cap=4.0):
    """
    The Gaussian deposition kernel low-passes a wave of wavenumber k = omega*n_ph by exp(-k^2 sigma_k^2/2),
    which would tilt the spectrum towards red.  Undo it (capped, so it can never amplify noise by > cap).
    """
    return np.exp(np.minimum(0.5 * (omega * n_ph * sigma_k) ** 2, np.log(cap)))


def pick_stations(Xc, Tc, n_stations=5, r_window=14.0):
    """Points along the central ray, equally spaced in path length over the stretch with r < r_window,
    the middle one snapped to periapsis."""
    r = np.linalg.norm(Xc, axis=1)
    inside = np.flatnonzero(r < r_window)
    if inside.size < 4:
        inside = np.arange(len(r))
    lo, hi = int(inside[0]), int(inside[-1])
    i_peri = int(lo + np.argmin(r[lo:hi + 1]))
    if n_stations <= 1:
        return [i_peri]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Xc, axis=0), axis=1))])
    targets = np.linspace(s[lo], s[hi], n_stations)
    idx = [int(np.argmin(np.abs(s - t))) for t in targets]
    idx[n_stations // 2] = i_peri
    return sorted(set(idx))


def local_frame(direction, plane_normal=(0.0, 0.0, 1.0)):
    """Right-handed triad (e_par along propagation, e_in in the orbital plane, e_out out of it)."""
    e_par = np.asarray(direction, float)
    e_par = e_par / np.linalg.norm(e_par)
    zn = np.asarray(plane_normal, float)
    e_out = zn - np.dot(zn, e_par) * e_par
    e_out /= np.linalg.norm(e_out)
    e_in = np.cross(e_out, e_par)
    return np.array([e_par, e_in, e_out])


class LocalGrid:
    """Anisotropic Cartesian grid tied to the packet's local frame (half extents along / in-plane / out-of-plane)."""

    def __init__(self, centre, frame, half_par, half_in, half_out, h, par_range=None, in_range=None):
        self.centre = np.asarray(centre, float)
        self.frame = np.asarray(frame, float)
        self.h = float(h)
        self.half = np.array([half_par, half_in, half_out], float)
        self.n = np.maximum(8, (2 * self.half / h).astype(int) | 1)
        self.lo = -self.half
        if par_range is not None:
            # asymmetric along-ray extent [lo, hi] (late stations: the dispersed pulse trails the carrier)
            lo, hi = float(par_range[0]), float(par_range[1])
            self.n[0] = max(8, int((hi - lo) / h) | 1)
            self.lo[0] = lo
        if in_range is not None:
            # asymmetric in-plane extent (late stations: the analogue bends the inner edge of the packet much more)
            lo, hi = float(in_range[0]), float(in_range[1])
            self.n[1] = max(8, int((hi - lo) / h) | 1)
            self.lo[1] = lo
        self.axes = [self.lo[k] + h * np.arange(self.n[k]) for k in range(3)]
        self.hi = self.lo + h * (self.n - 1)

    @property
    def nvox(self):
        return int(np.prod(self.n))

    def bounding_radius(self):
        """Radius of the sphere (centred on the carrier) that contains the whole box."""
        return float(np.linalg.norm(np.maximum(np.abs(self.lo), np.abs(self.hi))))

    def to_local(self, X):
        return (X - self.centre) @ self.frame.T


def _wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def colour_offsets(engine, medium, setup, lam, tau_c, n_eff_c, tau_dc=None, inside=True):
    """Group-delay offset dt_k and position offset ds_k (along the ray, at the observation time t*)
    of every colour relative to the carrier, at a station with accumulated optical path tau_c, of which tau_dc
    dispersive (device edge; = tau_c without one).  Outside the device every colour moves at the same speed 1/G0
    and keeps the delay it acquired inside."""
    if engine == "gr":
        z = np.zeros_like(lam)
        return z, z
    Gg, Gg0 = medium.Gg(lam), medium.Gg(setup.lam0)
    td = tau_c if tau_dc is None else tau_dc
    if inside:
        return (Gg - Gg0) * td, td * (Gg0 / Gg - 1.0) / n_eff_c
    return (Gg - Gg0) * td, -(Gg - Gg0) * td / (medium.G0 * n_eff_c)


def launch_rms(lam, a_k, cap):
    """Exact rms duration (= length at c = 1) of the undispersed pulse sum_k a_k exp(i w_k u) for THIS spectrum
    (the Gaussian formula lam0^2/(4 pi sigma) is only the continuum, untruncated estimate)."""
    omega = 2.0 * np.pi / lam
    U = min(0.45 * alias_period(lam), 40.0 * cap)
    u = np.linspace(-U, U, 12001)
    F = np.zeros(len(u), complex)
    for k in range(len(lam)):
        F += a_k[k] * np.exp(1j * omega[k] * u)
    I = np.abs(F) ** 2
    mu = np.sum(I * u) / np.sum(I)
    return float(np.sqrt(np.sum(I * (u - mu) ** 2) / np.sum(I)))


def windowed_launch_rms(lam, a_k, T_half):
    """rms duration of the undispersed launch pulse over the window |u| <= T_half (same window as the box)."""
    omega = 2.0 * np.pi / lam
    u = np.linspace(-T_half, T_half, 20001)
    F = np.zeros(len(u), complex)
    for k in range(len(lam)):
        F += a_k[k] * np.exp(1j * omega[k] * u)
    I = np.abs(F) ** 2
    mu = np.sum(I * u) / np.sum(I)
    return float(np.sqrt(np.sum(I * (u - mu) ** 2) / np.sum(I)))


def _insert_times(Xc, tau_arr, tg_arr, times):
    """
    Make sure the central-ray arrays have a sample at exactly each requested group time (linear interpolation
    between two RK4 steps, error ~ ds^2 / curvature radius, i.e. < 1e-5 M).  Returns the new arrays and the index
    of each requested time, in the order given.  An existing sample (|dt| < 1e-9) is reused, not duplicated.
    """
    Xc, tau_arr, tg_arr = np.array(Xc, float), np.array(tau_arr, float), np.array(tg_arr, float)
    for t in sorted(set(float(t) for t in times)):
        j = int(np.searchsorted(tg_arr, t))
        if (j < len(tg_arr) and abs(tg_arr[j] - t) < 1e-9) or (j > 0 and abs(tg_arr[j - 1] - t) < 1e-9):
            continue
        if j == 0 or j >= len(tg_arr):
            raise RuntimeError(f"station time t* = {t:.3f} M is outside the traced central ray "
                               f"(0 .. {tg_arr[-1]:.3f} M)")
        w = (t - tg_arr[j - 1]) / (tg_arr[j] - tg_arr[j - 1])
        Xc = np.insert(Xc, j, Xc[j - 1] + w * (Xc[j] - Xc[j - 1]), axis=0)
        tau_arr = np.insert(tau_arr, j, tau_arr[j - 1] + w * (tau_arr[j] - tau_arr[j - 1]))
        tg_arr = np.insert(tg_arr, j, t)
    idx = [int(np.argmin(np.abs(tg_arr - t))) for t in times]
    return Xc, tau_arr, tg_arr, idx


def station_schedule(setup, cfg, Xc, tau_arr, tg_arr):
    """
    Where (when) the packet is reconstructed.  Returns the central-ray arrays (with samples inserted at exactly the
    requested times when T_MAX is set), the station indices and one 'kind' per station:
        'lens'  -- the usual stations inside the lens region (pick_stations, unchanged), or the stations spread over
                   the part of the path covered by T_MAX when T_MAX ends inside/before the lens region;
        'late'  -- extra stations between the lens region and T_MAX (boxes sized for the trailing dispersed pulse).
    cfg.t_max = None returns exactly the stations of the previous version.
    """
    idx = pick_stations(Xc, tg_arr, cfg.n_stations, cfg.station_window * setup.b)
    if cfg.t_max is None:
        return Xc, tau_arr, tg_arr, idx, ["lens"] * len(idx)
    T = float(cfg.t_max)
    if T <= 2.0:
        raise ValueError(f"T_MAX = {T:g} M: the packet has not left the launch plane yet (use T_MAX > 2 M)")
    if tg_arr[-1] < T - 1e-9:
        raise RuntimeError(f"the central ray only reaches t* = {tg_arr[-1]:.2f} M < T_MAX = {T:g} M (captured?)")
    t_lens = [float(tg_arr[i]) for i in idx]
    gap = (t_lens[-1] - t_lens[0]) / max(1, len(t_lens) - 1)
    if T >= t_lens[-1] + 0.25 * gap:
        # the whole lens region is covered: keep its stations, add late ones equally spaced in time up to T_MAX
        n_late = max(1, int(cfg.n_late))
        t_late = list(np.linspace(t_lens[-1], T, n_late + 1)[1:])
        Xc, tau_arr, tg_arr, idx_all = _insert_times(Xc, tau_arr, tg_arr, t_lens + t_late)
        return Xc, tau_arr, tg_arr, idx_all, ["lens"] * len(t_lens) + ["late"] * len(t_late)
    # T_MAX ends inside (or before) the lens region: spread the stations over the stretch of path covered by then,
    # from the entry into the lens region (or from T_MAX / n if the packet has not reached it), last one at T_MAX
    n = max(1, int(cfg.n_stations))
    t0 = t_lens[0] if t_lens[0] < T - 0.25 * gap else T / n
    times = list(np.linspace(t0, T, n)) if n > 1 else [T]
    r = np.linalg.norm(Xc, axis=1)
    i_peri = int(np.argmin(r))
    if n > 2 and t0 < tg_arr[i_peri] < T:                 # periapsis reached: snap the nearest inner station to it
        k = 1 + int(np.argmin(np.abs(np.array(times[1:-1]) - tg_arr[i_peri])))
        times[k] = float(tg_arr[i_peri])
    Xc, tau_arr, tg_arr, idx_all = _insert_times(Xc, tau_arr, tg_arr, times)
    return Xc, tau_arr, tg_arr, idx_all, ["lens"] * len(idx_all)


def plan_stations(setup, cfg, engine, medium, Xc, tau_arr, tg_arr, idx=None, kinds=None):
    """
    Size each station's grid from what the physics will do to the packet there:
    along-ray half-extent = spread of the colours' arrival (analytic, power-weighted 1-99 %) + 3.2 sigma_FL.
    Also records the local group speed v, the local phase index n_loc, and the analytic duration ratio.
    'late' stations get an ASYMMETRIC along-ray box [lo, hi] (the dispersed pulse trails the carrier) capped at
    cfg.half_par_max_late; lens stations keep the symmetric box capped at cfg.half_par_max (unchanged).
    """
    if idx is None:
        idx = pick_stations(Xc, tg_arr, cfg.n_stations, cfg.station_window * setup.b)
    if kinds is None:
        kinds = ["lens"] * len(idx)
    lam_p, a_p = gaussian_spectrum(setup.lam0, setup.lam_sigma, 600, setup.range_sigma)
    pw = a_p ** 2 / np.sum(a_p ** 2)
    sig_launch = launch_rms(lam_p, a_p, setup.fourier)
    i_peri = int(np.argmin(np.linalg.norm(Xc, axis=1)))
    meta = []
    for i, kind in zip(idx, kinds):
        j0, j1 = max(0, i - 2), min(len(Xc) - 1, i + 2)
        dX = Xc[j1] - Xc[j0]
        frame = local_frame(dX)
        v = np.linalg.norm(dX) / (tg_arr[j1] - tg_arr[j0])          # local group speed along the path
        r = float(np.linalg.norm(Xc[i]))
        tau_dc, inside, G_max_loc = float(tau_arr[i]), True, 1.0
        if engine == "gr":
            sp = medium if isinstance(medium, Schwarzschild) else Schwarzschild()
            nd = float((Xc[i] / r) @ frame[0])
            n_loc = float(sp.index(r, nd ** 2))                         # |p|: coordinate wavenumber / omega
            n_eff_c = 1.0
        else:
            n_eff_c = float(medium.n_eff(r))
            n_loc = n_eff_c
            if medium.R is not None:
                tau_dc = float(medium.tau_d_from(tau_arr[i], tg_arr[i]))
                inside = medium.inside(Xc[i])
            G_max_loc = float(medium.G(setup.lam_lo)) if inside else medium.G0
        dt, dsx = colour_offsets(engine, medium, setup, lam_p, float(tau_arr[i]), n_eff_c, tau_dc, inside)
        sig_len = sig_launch * v
        lo, hi = _wquantile(dsx, pw, 0.01), _wquantile(dsx, pw, 0.99)
        half_par = float(np.clip(max(abs(lo), abs(hi)) + 3.2 * sig_len, 4.0 * sig_len, cfg.half_par_max))
        par_range = None
        if kind == "late":
            p_lo = float(np.clip(min(lo, 0.0) - 3.2 * sig_len, -cfg.half_par_max_late, -4.0 * sig_len))
            p_hi = float(np.clip(max(hi, 0.0) + 3.2 * sig_len, 4.0 * sig_len, cfg.half_par_max_late))
            par_range = (p_lo, p_hi)
            half_par = max(-p_lo, p_hi)
        mu = float(np.sum(pw * dt))
        var_dt = float(np.sum(pw * (dt - mu) ** 2))
        dur_pred = float(np.sqrt(sig_launch ** 2 + var_dt))
        meta.append(dict(index=int(i), r=r, centre=Xc[i].tolist(), tau_c=float(tau_arr[i]), t=float(tg_arr[i]),
                         tau_dc=tau_dc, inside=bool(inside), G_max_loc=G_max_loc,
                         v_loc=float(v), n_loc=float(n_loc), half_par=half_par, frame=frame,
                         sig_launch=sig_launch, var_dt=var_dt, dur_pred_ratio=dur_pred / sig_launch,
                         kind=kind, periapsis=bool(i == i_peri), par_range=par_range,
                         colour_spread=(float(lo), float(hi)), sig_len=float(sig_len),
                         colour_spread_all=(float(np.min(dsx)), float(np.max(dsx)))))
    return meta


def par_extent(m):
    """(lo, hi) of the along-ray box of a station (symmetric for lens stations)."""
    return m["par_range"] if m.get("par_range") is not None else (-m["half_par"], m["half_par"])


def choose_n_lam(setup, cfg, meta):
    """
    Smallest line count whose alias period 2 pi/d_omega keeps the temporal replica outside every box.  The replica
    is a copy of the WHOLE dispersed pulse (all colours, 250-850 nm, not only the 1-99 % that sizes the box) shifted
    by P along the ray, so P v must exceed the distance from the far box edge to the far end of the colour spread.
    (The previous criterion, P v > 1.1 x box length, let the replica's blue tail into the last lens boxes of the
    optical task and lengthened the pulse there by 2-3.5 %; in GR, without dispersion, both criteria coincide.)
    """
    def need(m):
        lo, hi = par_extent(m)
        old = 2.2 * m["half_par"] if m.get("par_range") is None else 1.1 * (hi - lo)
        a_lo, a_hi = m.get("colour_spread_all", (0.0, 0.0))
        full = max(hi - min(a_lo, 0.0), max(a_hi, 0.0) - lo) + 3.2 * m.get("sig_len", 0.0)
        return max(old, full) / m["v_loc"]
    P_req = max(need(m) for m in meta)          # time
    n_req = 1 + int(np.ceil(P_req * (1.0 / setup.lam_lo - 1.0 / setup.lam_hi)))
    if cfg.n_lam > 0:
        n = cfg.n_lam
        if n < n_req:
            print(f"    WARNING: n_lam = {n} gives an alias period "
                  f"{alias_period(gaussian_spectrum(setup.lam0, setup.lam_sigma, n, setup.range_sigma)[0]):.2f} M, "
                  f"shorter than the {P_req:.2f} M needed: temporal replicas will contaminate the boxes "
                  f"(>= {n_req} lines needed)")
        return n, P_req
    return max(cfg.n_lam_min, n_req), P_req


def du_span(table):
    return table[1] * (len(table[2]) - 2)


def pulse_table(lam, a_k, Gk, tau_c, t_star, u_lo, u_hi, max_phase_step=0.05):
    """F(u) = sum_k a_k exp{i [w_k G_k u + w_k (G_k tau_c - t*)]},  u = tau - tau_c, on a grid fine enough
    that the fastest phase advances <= max_phase_step per node (linear interpolation error ~ 3e-4)."""
    omega = 2.0 * np.pi / lam
    wG = omega * Gk
    du = max_phase_step / wG.max()
    n = int(np.ceil((u_hi - u_lo) / du)) + 2
    u = u_lo + du * np.arange(n)
    F = np.zeros(n, complex)
    phase0 = omega * (Gk * tau_c - t_star)
    for k in range(len(lam)):
        F += a_k[k] * np.exp(1j * (wG[k] * u + phase0[k]))
    return u_lo, du, F


def interp_table(table, u):
    u_lo, du, F = table
    x = (u - u_lo) / du
    i0 = np.clip(np.floor(x).astype(np.int64), 0, len(F) - 2)
    fr = np.clip(x - i0, 0.0, 1.0)
    return F[i0] * (1.0 - fr) + F[i0 + 1] * fr


#  Device edge: a sample's phase depends on two optical lengths, T_ph,k = G0 tau + (G_k - G0) tau_d.  Relative to the
#  carrier (tau_c, tau_dc) at t*, with u = tau - tau_c, the pulse is a function of u and of ONE slowly varying
#  quantity that is constant along each ray in a region:
#    inside the device   d = (tau - tau_d) - (tau_c - tau_dc)  (optical length travelled OUTSIDE; fixed once inside)
#        phase_k = w_k G_k u - w_k (G_k - G0) d + C_k
#    outside the device  e = tau_d - tau_dc                     (dispersive length; fixed once outside)
#        phase_k = w_k G0 u + w_k (G_k - G0) e + C_k
#  with C_k = w_k [G0 tau_c + (G_k - G0) tau_dc - t*].  Both are the same exact function; each sample uses the form
#  whose slow variable spans a small range there, tabulated on (u, slow) and interpolated bilinearly.

def pulse_table_2d(a_k, rate_u, rate_s, const, u_lo, u_hi, s_lo, s_hi, max_phase_step=0.05, max_nodes=8e6):
    """F(u, s) = sum_k a_k exp{i [rate_u_k u + rate_s_k s + const_k]} on a grid where no colour's phase advances
    more than max_phase_step per node along u or along s (along s the node count is capped at max_nodes)."""
    du = max_phase_step / float(np.max(np.abs(rate_u)))
    nu = int(np.ceil((u_hi - u_lo) / du)) + 2
    rs = float(np.max(np.abs(rate_s)))
    ds = max_phase_step / rs if rs > 0 else max(s_hi - s_lo, 1e-6)
    ns = int(np.ceil((s_hi - s_lo) / ds)) + 2
    if ns * nu > max_nodes:
        ns = max(2, int(max_nodes // nu))
        ds = max((s_hi - s_lo) / (ns - 2), 1e-12)
    u = u_lo + du * np.arange(nu)
    sv = s_lo + ds * np.arange(ns)
    Eu = np.exp(1j * np.outer(rate_u, u))                                      # (K, nu)
    Es = (a_k * np.exp(1j * const))[None, :] * np.exp(1j * np.outer(sv, rate_s))   # (ns, K)
    return u_lo, du, s_lo, ds, Es @ Eu


def interp_table_2d(table, u, s):
    u_lo, du, s_lo, ds, F = table
    x = (u - u_lo) / du
    y = (s - s_lo) / ds
    i0 = np.clip(np.floor(x).astype(np.int64), 0, F.shape[1] - 2)
    j0 = np.clip(np.floor(y).astype(np.int64), 0, F.shape[0] - 2)
    fx = np.clip(x - i0, 0.0, 1.0)
    fy = np.clip(y - j0, 0.0, 1.0)
    return ((F[j0, i0] * (1.0 - fx) + F[j0, i0 + 1] * fx) * (1.0 - fy)
            + (F[j0 + 1, i0] * (1.0 - fx) + F[j0 + 1, i0 + 1] * fx) * fy)


def device_weights(medium, lam, a_in, a_out, Gk, tau_c, tau_dc, t_star, grid, S, T, ids, margin, block=200):
    """
    The weight function of one station with a device edge: two tables (inside / outside form, see above) covering
    the samples that can reach the box.  S, T = (tau, tau_d): the traced (coarse) bundle, ids: the selected steps.
    A refined sample lies within `margin` of traced ones, so ranges taken over the traced samples in the box grown by
    `margin` (and on both sides of the edge within `margin`) cover every deposited sample.  a_in / a_out: colour
    amplitudes including the kernel compensation for the local wavenumbers inside / outside.
    """
    omega = 2.0 * np.pi / lam
    G0 = medium.G0
    const = omega * (G0 * tau_c + (Gk - G0) * tau_dc - t_star)
    gap = float(np.max(margin))
    rng = {"in": [np.inf, -np.inf, np.inf, -np.inf], "out": [np.inf, -np.inf, np.inf, -np.inf]}
    for k in range(0, len(ids), block):
        blk = ids[k:k + block]
        P = S[blk].astype(float)
        tau, taud = T[0][blk], T[1][blk]
        L = (P - grid.centre) @ grid.frame.T
        with np.errstate(invalid="ignore"):
            ok = (np.all((L >= grid.lo - margin) & (L <= grid.hi + margin), axis=-1) & np.isfinite(tau)
                  & np.isfinite(taud))
            r = np.linalg.norm(P, axis=-1)
        for side in ("in", "out"):
            msk = ok & ((medium.disp(P, grow=gap) > 0.5) if side == "in" else (medium.disp(P, grow=-gap) < 0.5))
            if not msk.any():
                continue
            u = tau[msk] - tau_c
            slow = ((tau[msk] - taud[msk]) - (tau_c - tau_dc)) if side == "in" else (taud[msk] - tau_dc)
            q = rng[side]
            q[:] = [min(q[0], u.min()), max(q[1], u.max()), min(q[2], slow.min()), max(q[3], slow.max())]
    tabs = {}
    for side, (u0, u1, s0, s1) in rng.items():
        if not np.isfinite(u0):
            continue
        pu, ps = 0.05 * (u1 - u0) + 0.02, 0.05 * (s1 - s0) + 0.02
        if side == "in":
            tabs[side] = pulse_table_2d(a_in, omega * Gk, -omega * (Gk - G0), const, u0 - pu, u1 + pu, s0 - ps, s1 + ps)
        else:
            tabs[side] = pulse_table_2d(a_out, omega * G0 * np.ones_like(Gk), omega * (Gk - G0), const,
                                        u0 - pu, u1 + pu, s0 - ps, s1 + ps)
    frame, centre = np.asarray(grid.frame, float), grid.centre

    def weight_of(tt, wt, Lloc):
        ins = medium.disp(centre + Lloc @ frame) > 0.5
        if "in" not in tabs:
            ins[:] = False
        elif "out" not in tabs:
            ins[:] = True
        out = np.empty(len(wt), complex)
        tau_s, taud_s = tt[:, 0], tt[:, 1]
        if ins.any():
            out[ins] = interp_table_2d(tabs["in"], tau_s[ins] - tau_c,
                                       (tau_s[ins] - taud_s[ins]) - (tau_c - tau_dc))
        if (~ins).any():
            out[~ins] = interp_table_2d(tabs["out"], tau_s[~ins] - tau_c, taud_s[~ins] - tau_dc)
        return wt * out
    weight_of.wants_positions = True
    weight_of.tables = tabs
    return weight_of


USE_NUMBA = True                 # use numba for the deposition when it is installed (pip install numba): ~4x faster
_NUMBA = {"tried": False, "fn": None}


def _numba_scatter():
    """Compiled Gaussian scatter (same kernel as the numpy path), or None if numba is not installed / disabled."""
    if not (USE_NUMBA and HAS_NUMBA):
        return None
    if not _NUMBA["tried"]:
        _NUMBA["tried"] = True
        try:
            @numba.njit(cache=False, nogil=True)
            def scatter(gg, wr, wi, nyp, nzp, m, inv, re, im):
                K = 2 * m + 1
                Wx = np.empty(K)
                Wy = np.empty(K)
                Wz = np.empty(K)
                for j in range(gg.shape[0]):
                    ix = int(np.floor(gg[j, 0]))
                    iy = int(np.floor(gg[j, 1]))
                    iz = int(np.floor(gg[j, 2]))
                    fx = gg[j, 0] - ix
                    fy = gg[j, 1] - iy
                    fz = gg[j, 2] - iz
                    for o in range(K):
                        Wx[o] = np.exp(inv * (o - m - fx) ** 2)
                        Wy[o] = np.exp(inv * (o - m - fy) ** 2)
                        Wz[o] = np.exp(inv * (o - m - fz) ** 2)
                    for a in range(K):
                        for b in range(K):
                            wab = Wx[a] * Wy[b]
                            base = ((ix + a - m) * nyp + (iy + b - m)) * nzp + iz - m
                            for c in range(K):
                                w = wab * Wz[c]
                                re[base + c] += w * wr[j]
                                im[base + c] += w * wi[j]

            _NUMBA["fn"] = scatter
        except Exception:
            _NUMBA["fn"] = None
    return _NUMBA["fn"]


class Depositor:
    """
    Add sum_j weight_j * Gaussian(X - Xs_j) onto a local grid (weights may be complex).  Compact-support
    scatter with a Gaussian of rms sigma_k truncated at 2.5 sigma_k (the (2m+1)^3 stencil of the previous version,
    same weights, same result to rounding), but vectorised: a batch of samples (a few consecutive ray steps) is
    accumulated on a compact index -- grid row (in-plane), column (out-of-plane), offset along the ray from the
    row's first voxel -- so the work follows the thin curved shell of samples rather than the whole slab of the
    grid that contains it, and the 125 stencil points are handled 25 at a time with no Python loop per point.
    prepare() only reads the depositor (safe to run on several threads); merge() adds a batch to the grid.
    """

    def __init__(self, grid, sigma_k):
        self.g, self.sk = grid, float(sigma_k)
        self.m = int(np.ceil(2.5 * self.sk / grid.h))
        self.P = 2 * self.m + 1                            # padding: every stencil point lands inside the array
        self.np_ = np.asarray(grid.n) + 2 * self.P
        self.nvox = int(np.prod(grid.n))
        self.re = np.zeros(int(np.prod(self.np_)), np.float32)
        self.im = np.zeros(int(np.prod(self.np_)), np.float32)
        self.offs = np.arange(-self.m, self.m + 1)
        self.inv = -0.5 * (grid.h / self.sk) ** 2

    def prepare(self, xi, weight):
        """xi: positions in the grid's LOCAL frame.  Returns a batch to merge, or None."""
        g, m, P = self.g, self.m, self.P
        ok = np.isfinite(weight) & np.isfinite(xi).all(1)
        for k in range(3):
            ok &= (xi[:, k] > g.lo[k] - m * g.h) & (xi[:, k] < g.lo[k] + (g.n[k] - 1 + m) * g.h)
        if not ok.any():
            return None
        xi, wt = xi[ok], weight[ok]
        gg = (xi - g.lo) / g.h
        if _numba_scatter() is not None:                     # compiled scatter, done in merge()
            return ("numba", np.ascontiguousarray(gg + P), np.ascontiguousarray(np.real(wt), dtype=np.float64),
                    np.ascontiguousarray(np.imag(wt), dtype=np.float64))
        i0 = np.floor(gg).astype(np.int64)
        frac = gg - i0
        i0 += P
        offs, K = self.offs, 2 * m + 1
        W = [np.exp(self.inv * (offs[:, None] - frac[None, :, k]) ** 2) for k in range(3)]     # (K, N) each
        nyp, nzp = int(self.np_[1]), int(self.np_[2])
        ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
        # reference voxel along the ray for every grid row: the smallest ix of the samples within +-2m rows
        rowmin = np.full(nyp, np.iinfo(np.int64).max // 4, np.int64)
        np.minimum.at(rowmin, iy, ix)
        rowref = rowmin.copy()
        for d in range(1, 2 * m + 1):
            rowref[d:] = np.minimum(rowref[d:], rowmin[:-d])
            rowref[:-d] = np.minimum(rowref[:-d], rowmin[d:])
        row_lo = int(iy.min()) - m
        nrow = int(iy.max()) + m - row_lo + 1
        rows = iy[None, :] + offs[:, None]                                          # (Ky, N)
        ref = rowref[rows]
        Kc = int((ix[None, :] - ref).max()) + 2 * m + 1
        yz_idx = ((rows - row_lo) * nzp)[:, None, :] + (iz[None, :] + offs[:, None])[None, :, :]   # (Ky, Kz, N)
        yz_idx = yz_idx * Kc + (ix[None, :] - ref + m)[:, None, :]
        Wyz = W[1][:, None, :] * W[2][None, :, :]                                   # (Ky, Kz, N)
        wr = np.real(wt)
        wi = np.imag(wt) if np.iscomplexobj(wt) else None
        C = nrow * nzp * Kc
        acc_r = np.zeros(C)
        acc_i = np.zeros(C) if wi is not None else None
        for a in range(K):
            idx = (yz_idx + offs[a]).ravel()
            wa = Wyz * W[0][a][None, None, :]
            acc_r += np.bincount(idx, (wa * wr).ravel(), C)
            if wi is not None:
                acc_i += np.bincount(idx, (wa * wi).ravel(), C)
        nzb = np.flatnonzero(acc_r) if acc_i is None else np.flatnonzero((acc_r != 0.0) | (acc_i != 0.0))
        row = nzb // (nzp * Kc) + row_lo
        col = (nzb // Kc) % nzp
        flat = ((rowref[row] + nzb % Kc - m) * nyp + row) * nzp + col
        return "vec", flat, acc_r[nzb], (acc_i[nzb] if acc_i is not None else None)

    def merge(self, kind, a, b, c):
        if kind == "numba":                                   # padded coordinates, real and imaginary weights
            _numba_scatter()(a, b, c, int(self.np_[1]), int(self.np_[2]), self.m, self.inv, self.re, self.im)
            return
        self.re[a] += b                                       # voxel indices are unique within a batch
        if c is not None:
            self.im[a] += c

    def add_local(self, xi, weight, chunk=150_000):
        for lo in range(0, len(xi), chunk):
            r = self.prepare(np.asarray(xi[lo:lo + chunk], np.float64), weight[lo:lo + chunk])
            if r is not None:
                self.merge(*r)

    def add(self, Xs, weight, chunk=150_000):
        """Positions in the global frame."""
        self.add_local(self.g.to_local(Xs), weight, chunk)

    def result(self):
        P = self.P
        nx, ny, nz = (int(v) for v in self.g.n)
        shape = tuple(int(v) for v in self.np_)
        out = np.empty((nx, ny, nz), np.complex64)
        out.real = self.re.reshape(shape)[P:P + nx, P:P + ny, P:P + nz]
        out.imag = self.im.reshape(shape)[P:P + nx, P:P + ny, P:P + nz]
        self.re = self.im = None
        return out


def lattice_refinement(cfg, bundle, S, sel, fine_spacing=None, core_sigma=None):
    """
    Refinement factors (along eta, along zeta) needed at one station.  Lensing stretches the ray map (strongly
    in-plane for the analogue): rays that were cfg.fine_spacing apart at launch can be several kernel widths
    apart at the station, and the deposited field then ripples at the ray spacing.  Measure the gaps of the
    traced (coarse) lattice at the step closest to the station centre and refine until they are <= fine_spacing.
    Also returns the largest gap (used as a safety margin when the step range is trimmed to the box).
    core_sigma: size the refinement on the rays launched within core_sigma x sigma of the axis only (late stations:
    the analogue stretches the faint outer edge of the packet far more than its core, and refining the whole lattice
    for the edge would multiply the work for < 4 % of the intensity; the edge then keeps a small ripple).
    """
    fine = cfg.fine_spacing if fine_spacing is None else float(fine_spacing)
    ny, nz = bundle["shape"]
    ids = np.flatnonzero(sel)
    k = len(ids) // 2          # mid-point of the recorded stretch = the station centre
    P0 = S[ids[k]].reshape(ny, nz, 3).astype(float)
    if not np.isfinite(P0).all():
        return cfg.refine, cfg.refine, False, np.inf
    dE = np.linalg.norm(np.diff(P0, axis=0), axis=-1)
    dZ = np.linalg.norm(np.diff(P0, axis=1), axis=-1)
    ge, gz = dE.max(), dZ.max()
    ge_r, gz_r = ge, gz
    if core_sigma is not None:
        lim = core_sigma * bundle["sigma"]
        core = (np.abs(bundle["eta"]) <= lim + 1e-12) & (np.abs(bundle["zeta"]) <= lim + 1e-12)
        core = core.reshape(ny, nz)
        me, mz = core[:-1] & core[1:], core[:, :-1] & core[:, 1:]
        if me.any() and mz.any():
            ge_r, gz_r = dE[me].max(), dZ[mz].max()
    fe = int(np.ceil(1.25 * ge_r / fine))
    fz = int(np.ceil(1.25 * gz_r / fine))
    capped = fe > cfg.max_refine or fz > cfg.max_refine
    return int(np.clip(fe, 1, cfg.max_refine)), int(np.clip(fz, 1, cfg.max_refine)), capped, float(max(ge, gz))


def ray_tube(P, d_eta, d_zeta, e_par):
    """
    Signed cross-section of the ray tube, J = (dx/d eta  x  dx/d zeta) . e_par, on a (steps, n_eta, n_zeta, 3)
    lattice of ray positions.  J = 1 on the launch plane (up to the launch calibration); it changes sign, ray by
    ray, when the ray crosses a caustic (here: the out-of-plane focal line on the symmetry axis).
    """
    dE = np.gradient(P, d_eta, axis=1)
    dZ = np.gradient(P, d_zeta, axis=2)
    return np.einsum("...k,k->...", np.cross(dE, dZ), np.asarray(e_par, float))


def amplitude_factor(J, jacobian, maslov):
    """
    Per-ray factor applied on top of the launch weights.  The deposited ray density already gives an amplitude
    ~ 1/|J|; jacobian=True multiplies by sqrt|J| -> amplitude ~ 1/sqrt|J| (geometric optics, energy conserving:
    intensity ~ ray density, as for the photons of a ray cloud).  maslov=True: a ray that has crossed the caustic
    (J < 0) gets the -pi/2 Maslov / Gouy phase, exp(-i pi/2) = -i, for the exp[+i w (T - t)] convention used here.
    """
    f = np.ones(J.shape)
    if jacobian:
        f = np.sqrt(np.maximum(np.abs(J), 1e-9))
    if maslov:
        f = np.where(J < 0, -1j, 1.0) * f
    return f


class StationSampler:
    """
    The ray samples of one station: the traced (coarse) lattice over the selected steps, refined by cubic
    interpolation to the factors (fe, fz), with launch weights x Jacobian amplitude (x Maslov phase) -- the same
    family and weights as the previous station_samples, but
      - the coarse lattice is moved to the box's LOCAL frame before the refinement (the refinement is linear, so
        this equals transforming the refined samples, at a fraction of the cost), and positions and times are
        refined together in one matrix product;
      - J = (dx/d eta x dx/d zeta) . e_par is evaluated on the refined local lattice (e_par = first local axis),
        exactly as before up to rounding.
    chunks() lists the step groups; sampler(ids) returns (local positions, times, weights) for one group.  Calls are
    independent (read-only access to the traced bundle), so groups can be processed on several threads.
    """

    def __init__(self, cfg, bundle, S, T, sel, grid, factors, jacobian=False, maslov=False, stride=1,
                 max_samples=150_000):
        self.bundle, self.S, self.T, self.grid = bundle, S, T, grid
        self.ny, self.nz = bundle["shape"]
        self.fe, self.fz = factors
        self.jacobian, self.maslov, self.stride = jacobian, maslov, int(stride)
        self.R = np.asarray(grid.frame, float).T
        self.e_loc = np.array([1.0, 0.0, 0.0])                       # e_par in the local frame
        if self.fe == 1 and self.fz == 1:
            m, n = self.ny, self.nz
        else:
            m, n = int(round(self.ny * self.fe)), int(round(self.nz * self.fz))
        ids_all = np.flatnonzero(sel)
        if self.stride > 1:
            ids_all = ids_all[::self.stride]
        k = max(1, int(max_samples // (m * n)))
        self._chunks = [ids_all[i:i + k] for i in range(0, len(ids_all), k)]
        if not (self.fe == 1 and self.fz == 1):              # launch weights on the refined lattice
            bd = bundle
            a_ = np.linspace(bd["eta"].min(), bd["eta"].max(), m)
            b_ = np.linspace(bd["zeta"].min(), bd["zeta"].max(), n)
            A, B = np.meshgrid(a_, b_, indexing="ij")
            self.wf = np.exp(-(A ** 2 + B ** 2) / (4.0 * bd["sigma"] ** 2)) * (a_[1] - a_[0]) * (b_[1] - b_[0])
            self.da, self.db = a_[1] - a_[0], b_[1] - b_[0]

    def chunks(self):
        return self._chunks

    def __call__(self, ids):
        ny, nz, g = self.ny, self.nz, self.grid
        P = self.S[ids].reshape(-1, ny, nz, 3).astype(float)
        multi = isinstance(self.T, (tuple, list))                     # several time channels (device edge)
        if multi:
            Q = np.stack([t[ids] for t in self.T], axis=-1).reshape(-1, ny, nz, len(self.T)).astype(float)
        else:
            Q = self.T[ids].reshape(-1, ny, nz).astype(float)
        L = (P - g.centre) @ self.R                                   # local frame
        need_J = self.jacobian or self.maslov
        finite = np.isfinite(P).all() and np.isfinite(Q).all()
        if (self.fe == 1 and self.fz == 1) or not finite:
            w = np.tile(self.bundle["w"], P.shape[0])
            if need_J and finite:
                sp = self.bundle["spacing"]
                w = w * amplitude_factor(ray_tube(L, sp, sp, self.e_loc), self.jacobian, self.maslov).reshape(-1)
            if self.stride > 1:
                w = w * self.stride
            return L.reshape(-1, 3), (Q.reshape(-1, Q.shape[-1]) if multi else Q.reshape(-1)), w
        F = refine_lattice(np.concatenate([L, Q if multi else Q[..., None]], axis=-1), self.fe, self.fz)
        Lf, Qf = F[..., :3], (F[..., 3:] if multi else F[..., 3])
        w = np.broadcast_to(self.wf, Lf.shape[:3])
        if need_J:
            w = w * amplitude_factor(ray_tube(Lf, self.da, self.db, self.e_loc), self.jacobian, self.maslov)
        if self.stride > 1:
            w = w * self.stride
        return Lf.reshape(-1, 3), (Qf.reshape(-1, Qf.shape[-1]) if multi else Qf.reshape(-1)), np.asarray(w).reshape(-1)


N_THREADS = 0                    # threads used to build each station's field; 0 = automatic (one per core, max 8)


def deposit_station(dep, sampler, weight_of, n_threads=None):
    """
    Run the sampler over all its step groups and deposit the samples with weights weight_of(times, weights).  The
    groups are sampled and accumulated by worker threads (numpy releases the interpreter lock in the heavy array
    operations); the accumulated batches are added to the grid by this thread, so the result does not depend on
    the number of threads (up to rounding).
    """
    pos = getattr(weight_of, "wants_positions", False)

    def work(ids):
        L, tt, wt = sampler(ids)
        return dep.prepare(L, weight_of(tt, wt, L) if pos else weight_of(tt, wt))
    chunks = sampler.chunks()
    n = n_threads if n_threads else (N_THREADS or min(8, os.cpu_count() or 1))
    if n <= 1 or len(chunks) < 2:
        for ids in chunks:
            r = work(ids)
            if r is not None:
                dep.merge(*r)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n) as ex:
        pending = deque()
        for ids in chunks:
            pending.append(ex.submit(work, ids))
            while len(pending) > n:
                r = pending.popleft().result()
                if r is not None:
                    dep.merge(*r)
        while pending:
            r = pending.popleft().result()
            if r is not None:
                dep.merge(*r)


def _select_steps(S, centre, rec_R, block=400):
    sel = np.zeros(S.shape[0], bool)
    for lo in range(0, S.shape[0], block):
        d = S[lo:lo + block].astype(float) - centre
        with np.errstate(invalid="ignore"):
            sel[lo:lo + block] = np.nanmin(np.einsum("sij,sij->si", d, d), axis=1) < rec_R ** 2
    return sel


def _trim_margin(bundle, S, sel, grid, gap):
    """Per-axis (local frame) margin for _trim_steps_to_box: 1.5 x the largest coordinate difference between
    neighbouring traced rays at the station centre (along the ray this is far smaller than the in-plane gap)."""
    ny, nz = bundle["shape"]
    ids = np.flatnonzero(sel)
    P0 = S[ids[len(ids) // 2]].reshape(ny, nz, 3).astype(float)
    if not np.isfinite(P0).all():
        return np.full(3, gap)
    L0 = (P0 - grid.centre) @ np.asarray(grid.frame, float).T
    d = np.maximum(np.abs(np.diff(L0, axis=0)).max(axis=(0, 1)), np.abs(np.diff(L0, axis=1)).max(axis=(0, 1)))
    return np.minimum(1.5 * d, gap)


def _trim_steps_to_box(S, grid, sel, margin, block=400):
    """
    Of the steps selected by the station sphere keep those where at least one traced ray lies inside the box grown
    by `margin` (>= largest lattice gap + kernel reach).  The dropped steps cannot deposit anything in the box,
    so the field is unchanged (to rounding); the gain is large for thin boxes (GR: 0.9 M long, sphere ~6 M wide).
    """
    out = np.zeros_like(sel)
    ids = np.flatnonzero(sel)
    lo_b, hi_b = grid.lo - margin, grid.hi + margin
    for k in range(0, len(ids), block):
        blk = ids[k:k + block]
        L = (S[blk].astype(float) - grid.centre) @ grid.frame.T
        with np.errstate(invalid="ignore"):
            inside = np.all((L >= lo_b) & (L <= hi_b), axis=-1)
        out[blk] = inside.any(axis=1)
    return out


def caustic_status(bundle, S, sel, e_par):
    """
    Signed ray-tube cross-section of the traced lattice at the LAST selected step (latest time; a ray crosses the
    out-of-plane focal line at most once, so a ray that has not crossed there has not crossed before) and at the
    middle one.  Returns (any ray crossed at the last step, fraction of the packet's launch intensity whose rays
    have crossed at the middle step).  Rays far from the axis of the packet can cross long before its core: in the
    analogue the inner edge (smaller b, stronger bending) reaches the focal line well before the central ray.
    """
    ny, nz = bundle["shape"]
    ids = np.flatnonzero(sel)
    if ids.size == 0:
        return False, 0.0
    sp = bundle["spacing"]
    out = []
    for i in (ids[-1], ids[len(ids) // 2]):
        P = S[i].reshape(1, ny, nz, 3).astype(float)
        if not np.isfinite(P).all():
            out.append(None)
            continue
        out.append(ray_tube(P, sp, sp, e_par)[0])
    J_last, J_mid = out
    w2 = bundle["w"].reshape(ny, nz) ** 2                      # launch INTENSITY weights
    any_crossed = any(bool(np.nanmin(J) <= 0.0) for J in (J_last, J_mid) if J is not None)
    frac = float(np.sum(w2 * (J_mid < 0)) / np.sum(w2)) if J_mid is not None else float("nan")
    return any_crossed, frac


def moments(grid, psi):
    """Intensity-weighted centroid and RMS widths in the local frame (from the marginals: no full-size temporaries
    beyond |psi|^2 in single precision; sums in double precision)."""
    I = np.abs(psi) ** 2
    I01 = I.sum(axis=2, dtype=np.float64)                        # (n_par, n_in)
    Iz = I.sum(axis=(0, 1), dtype=np.float64)                    # (n_out,)
    del I
    tot = float(I01.sum())
    if tot <= 0:
        return dict(power=0.0, centroid=[np.nan] * 3, rms=[np.nan] * 3, tilt_deg=np.nan)
    out_c, out_s = [], []
    for k, prof in enumerate((I01.sum(axis=1), I01.sum(axis=0), Iz)):
        ax = grid.axes[k]
        c = float(np.sum(prof * ax) / tot)
        v = float(np.sum(prof * (ax - c) ** 2) / tot)
        out_c.append(c)
        out_s.append(float(np.sqrt(max(v, 0.0))))
    a0 = (grid.axes[0] - out_c[0])[:, None]
    a1 = (grid.axes[1] - out_c[1])[None, :]
    cov = float(np.sum(I01 * a0 * a1) / tot)
    # arrival-front tilt: how far the pulse centre shifts along the ray per unit in-plane displacement
    tilt = np.degrees(np.arctan(cov / max(out_s[1] ** 2, 1e-30)))
    # along-ray rms with the (linear) front tilt removed, i.e. the pulse length measured along the local ray at
    # fixed in-plane position.  In GR the coordinate phase fronts are NOT perpendicular to the coordinate ray
    # direction (dx/dl = p - (2M/r)(n.p) n is not parallel to p), so the tilt is a coordinate effect of a few degrees
    # (zero at periapsis) that inflates the plain along-ray rms by up to ~5 %.
    par_front = float(np.sqrt(max(out_s[0] ** 2 - cov ** 2 / max(out_s[1] ** 2, 1e-30), 0.0)))
    # fringe spacing: intensity-weighted mean phase advance per voxel along the ray (lag-1 autocorrelation)
    c1 = np.vdot(psi[:-1].ravel(), psi[1:].ravel())
    k_par = abs(float(np.angle(c1))) / grid.h
    lam_fringe = float(2.0 * np.pi / k_par) if k_par > 0 else float("nan")
    return dict(power=float(tot), centroid=out_c, rms=out_s, tilt_deg=float(tilt), rms_par_front=par_front,
                lam_fringe=lam_fringe)


# =====================================================================
#  PART 3 -- pictures
# =====================================================================
if WHITE_BACKGROUND:
    BG = "#ffffff"
    FG = "#141418"
    FG2 = "#4b4b58"          # secondary text
    ACCENT = "#b06400"       # station identity / headings (dark amber: readable on white)
    WARN = "#c4381b"         # flags
    INK, INK_GAIN = (0.0, 0.0, 0.0), 1.8                 # faint lines (spines, separators, grid): dark on white
    PH_COL, EDGE_COL, CONTOUR_COL = "#1f6fd1", "#138a6b", "#111111"
else:
    BG = "#08080c"
    FG = "#e8e8ee"
    FG2 = "#a9a9b8"
    ACCENT = "#f5c542"
    WARN = "#ff8a5c"
    INK, INK_GAIN = (1.0, 1.0, 1.0), 1.0
    PH_COL, EDGE_COL, CONTOUR_COL = "#4da6ff", "#7fd1b9", ACCENT


def _ink(alpha):
    """Faint line colour of the current background (alpha as tuned on the dark one)."""
    return (*INK, min(1.0, alpha * INK_GAIN))


def _cs_cmap():
    """|psi| cross-section colours: magma on the dark background; white -> magma on white (zero = paper)."""
    if not WHITE_BACKGROUND:
        return plt.get_cmap("magma")
    from matplotlib.colors import LinearSegmentedColormap
    mg = plt.get_cmap("magma")
    return LinearSegmentedColormap.from_list("white_magma", ["#ffffff"] + [mg(x) for x in (0.92, 0.75, 0.55, 0.33, 0.1)])

# font sizes of the pictures (one place to tune them)
FS = dict(suptitle=21, subtitle=13.5, row=16.5, colhead=14.5, label=12.5, tick=10.5, info=12, info_head=12,
          cbar=10.5, legend=12, station=13)


def _dark(ax, three_d=False):
    ax.set_facecolor(BG)
    if three_d:
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.pane.fill = False
            pane.pane.set_edgecolor(_ink(0.12))
            pane.label.set_color(FG)
            pane.set_tick_params(colors=FG2, labelsize=FS["tick"] - 1.5)
        ax.grid(True, alpha=0.12)
    else:
        for s in ax.spines.values():
            s.set_color(_ink(0.25))
        ax.tick_params(colors=FG2, labelsize=FS["tick"])
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)


def _mc_step(grid):
    """Sub-sampling for drawing isosurfaces: 1 for the usual boxes, coarser for very large late boxes."""
    return max(1, int(round((grid.nvox / 3.0e7) ** (1.0 / 3.0))))


def isosurface(grid, A, levels=(0.35, 0.65), max_faces=150_000):
    """Isosurfaces of |psi| (A) at fractions `levels` of its peak, vertices in the local frame.  A surface with more
    than max_faces triangles (the huge late packets of T_MAX runs: millions) is recomputed on a coarser grid -- it is
    only drawn, and matplotlib cannot draw millions of triangles in reasonable memory."""
    peak = float(A.max())
    out = []
    if peak <= 0:
        return out
    s0 = _mc_step(grid)
    for lv in levels:
        s = s0
        for _ in range(3):
            As = A[::s, ::s, ::s] if s > 1 else A
            try:
                v, f, _, _ = measure.marching_cubes(As, level=lv * peak, spacing=(grid.h * s,) * 3)
            except (ValueError, RuntimeError):
                v = None
                break
            if len(f) <= max_faces:
                break
            s = s * int(np.ceil(np.sqrt(len(f) / max_faces)))
        if v is None:
            continue
        out.append((v + grid.lo, f, lv))
    return out


def isosurface_points(grid, A, levels=(0.35, 0.65)):
    peak = float(A.max())
    out = []
    if peak <= 0:
        return out
    s = _mc_step(grid)
    As = A[::s, ::s, ::s] if s > 1 else A
    Xg, Yg, Zg = np.meshgrid(*[ax_[::s] for ax_ in grid.axes], indexing="ij")
    prev = np.inf
    for lv in levels:
        mask = (As >= lv * peak) & (As < prev)
        prev = lv * peak
        out.append((np.column_stack([Xg[mask], Yg[mask], Zg[mask]]), lv))
    return out


def packet_extent(grid, A, level=0.02, pad=0.15):
    """Local-frame bounds of the region where |psi| >= level * max (each axis), padded: used to zoom the panels."""
    peak = float(A.max())
    out = []
    for k in range(3):
        other = tuple(j for j in range(3) if j != k)
        prof = A.max(axis=other)                                    # 1-D profile, no full-size mask
        idx = np.flatnonzero(prof >= level * peak) if peak > 0 else np.arange(len(prof))
        if idx.size == 0:
            lo, hi = grid.lo[k], grid.hi[k]
        else:
            lo, hi = grid.axes[k][idx[0]], grid.axes[k][idx[-1]]
        w = max(hi - lo, 4 * grid.h)
        lo, hi = max(lo - pad * w, grid.lo[k]), min(hi + pad * w, grid.hi[k])
        out.append((float(lo), float(hi)))
    return out


def station_view(grid, psi):
    """
    Everything the pictures need from one station's 3-D field, computed once right after the field is built so the
    field itself can be released (memory then no longer grows with the number of stations): isosurfaces, the cut
    in the orbital plane, the cross-section at the peak and the zoom bounds.
    """
    A = np.abs(psi)
    kz = int(grid.n[2] // 2)
    mx = float(A.max()) or 1.0
    ix = int(np.argmax(np.einsum("ijk,ijk->i", A, A, dtype=np.float64)))
    view = dict(grid=grid, kz=kz, ix=ix,
                bnd=packet_extent(grid, A), bnd3d=packet_extent(grid, A, level=0.25, pad=0.25),
                slice_re=(np.real(psi[:, :, kz]) / mx).astype(np.float32),
                slice_env=A[:, :, kz].astype(np.float32), cross=A[ix, :, :].astype(np.float32))
    if HAS_SKIMAGE:
        view["iso"] = isosurface(grid, A, (0.35, 0.65))
        view["iso50"] = [(v_, f) for v_, f, lv in isosurface(grid, A, (0.5,), max_faces=80_000)]
    else:
        view["iso"] = isosurface_points(grid, A, (0.35, 0.65))
        view["iso50"] = [(p, None) for p, lv in isosurface_points(grid, A, (0.5,)) if len(p)]
    return view


def draw_isosurface(ax, view, cmap="magma", alphas=(0.18, 0.5), zoom=1.2, shade=False):
    if HAS_SKIMAGE:
        for (v, f, lv), al in zip(view["iso"], alphas):
            col = plt.get_cmap(cmap)(0.25 + 0.6 * lv)
            try:
                if not shade:
                    raise TypeError
                from matplotlib.colors import LightSource
                mesh = Poly3DCollection(v[f], alpha=al, linewidths=0, facecolors=col, shade=True,
                                        lightsource=LightSource(azdeg=300, altdeg=35))
            except TypeError:                                          # no shading (or matplotlib < 3.7)
                mesh = Poly3DCollection(v[f], alpha=al, linewidths=0)
                mesh.set_facecolor(col)
            ax.add_collection3d(mesh)
    else:
        for (pts, lv), al in zip(view["iso"], alphas):
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=plt.get_cmap(cmap)(0.25 + 0.6 * lv),
                           alpha=min(1.0, al + 0.25), s=4, linewidths=0)
    bounds = view["bnd3d"]
    ax.set_xlim(*bounds[0]); ax.set_ylim(*bounds[1]); ax.set_zlim(*bounds[2])
    span = np.array([b[1] - b[0] for b in bounds])
    aspect = tuple(np.maximum(span, 0.18 * span.max()))                # true proportions, but never a flat sheet
    try:
        ax.set_box_aspect(aspect, zoom=zoom)
    except TypeError:                                                  # matplotlib < 3.6
        ax.set_box_aspect(aspect)


def _station_header(m, i, setup, cfg, n_total):
    """Bold row title: station name and role, radius, time (M and physical)."""
    role = []
    if m.get("periapsis"):
        role.append("periapsis")
    if m["kind"] == "late":
        role.append("after the lens region")
    if cfg.t_max is not None and i == n_total - 1:
        role.append("T_MAX")
    head = f"S{i + 1}" + (f"  ·  {', '.join(role)}" if role else "")
    sub = (f"r = {m['r']:.2f} M      t* = {m['t']:.1f} M  ({fmt_time(m['t'], setup.M_um)})")
    return head, sub


def fringe_window(view, lam_fringe, lo, hi, max_periods):
    """Along-ray range for a Re psi panel: (lo, hi) unchanged if it holds <= max_periods fringe periods, otherwise a
    window of max_periods periods centred on the intensity peak (only if that zooms by x1.5 or more).
    Returns (lo, hi, zoom factor)."""
    if not lam_fringe or not np.isfinite(lam_fringe) or (hi - lo) / lam_fringe <= 1.5 * max_periods:
        return lo, hi, 1.0                    # (a zoom below x1.5 is not worth losing the whole pulse for)
    g = view["grid"]
    prof = (view["slice_env"].astype(np.float64) ** 2).sum(axis=1)
    xi_pk = float(np.linspace(g.lo[0], g.hi[0], g.n[0])[int(np.argmax(prof))])
    half = 0.5 * max_periods * lam_fringe
    return xi_pk - half, xi_pk + half, float((hi - lo) / (2.0 * half))


def station_panel(fig, gs_row, view, info):
    grid = view["grid"]
    bnd = view["bnd"]
    label_kw = dict(fontsize=FS["label"], color=FG)

    # --- 3-D isosurfaces --------------------------------------------------------------------------------------
    axA = fig.add_subplot(gs_row[0], projection="3d")
    _dark(axA, True)
    draw_isosurface(axA, view)
    axA.set_xlabel(r"$\xi_\parallel/M$", labelpad=4, **label_kw)
    axA.set_ylabel(r"$\xi_{\rm in}/M$", labelpad=4, **label_kw)
    axA.set_zlabel(r"$\xi_{\rm out}/M$", labelpad=2, **label_kw)
    from matplotlib.ticker import MaxNLocator
    spans = [b[1] - b[0] for b in view["bnd3d"]]
    for a3, sp in zip((axA.xaxis, axA.yaxis, axA.zaxis), spans):
        a3.set_major_locator(MaxNLocator(1 if sp < 0.15 * max(spans) else 2 if sp < 0.3 * max(spans) else 4))
    axA.view_init(elev=22, azim=-58)

    ext_par = (grid.lo[0], grid.hi[0])
    ext_in = (grid.lo[1], grid.hi[1])
    ext_out = (grid.lo[2], grid.hi[2])

    # --- Re psi in the orbital plane ---------------------------------------------------------------------------
    axB = fig.add_subplot(gs_row[1])
    _dark(axB)
    imB = axB.imshow(view["slice_re"].T, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, extent=[*ext_par, *ext_in],
                     aspect="auto", interpolation="bilinear")
    env = view["slice_env"].T
    if max(env.shape) > 400:      # large late boxes: smooth the residual ray-spacing ripple out of the guide contours
        from scipy.ndimage import gaussian_filter
        env = gaussian_filter(env, 1.5)
    if env.max() > 0:
        axB.contour(np.linspace(*ext_par, grid.n[0]), np.linspace(*ext_in, grid.n[1]), env / env.max(),
                    levels=[0.35, 0.65], colors=CONTOUR_COL, linewidths=1.1, alpha=0.95)
    lo_, hi_, zoom = fringe_window(view, info.get("lam_fringe_expected"), bnd[0][0], bnd[0][1], 3 * PAPER_MAX_FRINGES)
    axB.set_xlim(lo_, hi_); axB.set_ylim(*bnd[1])
    if zoom > 1.01:
        axB.text(0.01, 0.98, f"zoom x{zoom:.0f} along the ray (fringes)", transform=axB.transAxes, ha="left", va="top",
                 color=FG2, fontsize=FS["tick"])
    axB.set_xlabel(r"along the ray  $\xi_\parallel/M$", **label_kw)
    axB.set_ylabel(r"in-plane  $\xi_{\rm in}/M$", **label_kw)
    cb = fig.colorbar(imB, ax=axB, fraction=0.035, pad=0.015)
    cb.ax.tick_params(colors=FG2, labelsize=FS["cbar"])
    cb.set_ticks([-1, 0, 1])
    cb.outline.set_edgecolor(_ink(0.25))

    # --- |psi| cross-section -----------------------------------------------------------------------------------
    axC = fig.add_subplot(gs_row[2])
    _dark(axC)
    cs = view["cross"].T
    imC = axC.imshow(cs / (cs.max() or 1.0), origin="lower", cmap=_cs_cmap(), vmin=0, vmax=1,
                     extent=[*ext_in, *ext_out], aspect="equal", interpolation="bilinear")
    axC.set_xlim(*bnd[1]); axC.set_ylim(*bnd[2])
    axC.set_xlabel(r"in-plane  $\xi_{\rm in}/M$", **label_kw)
    axC.set_ylabel(r"out-of-plane  $\xi_{\rm out}/M$", **label_kw)
    cb = fig.colorbar(imC, ax=axC, fraction=0.045, pad=0.02)
    cb.ax.tick_params(colors=FG2, labelsize=FS["cbar"])
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_edgecolor(_ink(0.25))

    # --- numbers ----------------------------------------------------------------------------------------------
    axD = fig.add_subplot(gs_row[3])
    axD.axis("off")
    axD.set_facecolor(BG)
    lines = [("RMS size  [M]", None),
             ("\u03c3_L  (along)", f"{info['rms'][0]:.3f}"),
             ("\u03c3_W  (in-plane)", f"{info['rms'][1]:.3f}"),
             ("\u03c3_H  (out of plane)", f"{info['rms'][2]:.3f}"),
             (None, None),
             ("Pulse duration ÷ launch", None),
             ("3-D", f"{info['duration_ratio']:.2f}"),
             ("3-D, tilt removed", f"{info.get('duration_ratio_front', float('nan')):.2f}"),
             ("1-D exact", f"{info.get('dur_1d_ratio', float('nan')):.2f}"),
             (None, None),
             ("Fringe spacing [M]", None),
             ("measured", f"{info.get('lam_fringe', float('nan')):.3f}"),
             ("expected", f"{info.get('lam_fringe_expected', float('nan')):.3f}"),
             (None, None),
             ("\u03c3_W/\u03c3_H vs S1", f"×{info['shear']:.2f}"),
             ("Arrival-front tilt", f"{info['tilt_deg']:+.1f}°")]
    y, dy = 1.0, 0.067
    for key, val in lines:
        if key is None:
            y -= 0.4 * dy
            continue
        if val is None:
            axD.text(0.0, y, key, color=ACCENT, fontsize=FS["info_head"], fontweight="bold", va="top",
                     transform=axD.transAxes)
        elif key.startswith(("\u03c3_W/", "Arrival")):
            axD.text(0.0, y, key, color=ACCENT, fontsize=FS["info_head"], fontweight="bold", va="top",
                     transform=axD.transAxes)
            axD.text(1.0, y, val, color=FG, fontsize=FS["info"], va="top", ha="right", family="monospace",
                     transform=axD.transAxes)
        else:
            axD.text(0.06, y, key, color=FG2, fontsize=FS["info"], va="top", transform=axD.transAxes)
            axD.text(1.0, y, val, color=FG, fontsize=FS["info"], va="top", ha="right", family="monospace",
                     fontweight="bold", transform=axD.transAxes)
        y -= dy
    flags = []
    if info.get("focal") == "inside":
        flags.append("focal line inside the packet:\nray optics not valid here")
    elif info.get("focal") == "past":
        flags.append("past the focal line\n(Maslov phase −π/2 applied)")
    if info.get("h", None) is not None and info.get("h_ref") is not None and info["h"] > info["h_ref"] * (1 + 1e-9):
        flags.append(f"coarser voxel h = {info['h']:.3f} M")
    if info.get("trim_par", 1.0) < 1.0:
        flags.append(f"box clipped along the ray (x{info['trim_par']:.2f})")
    if flags:
        axD.text(0.0, y - 0.02, "\n".join(flags), color=WARN, fontsize=FS["info"] - 1.5, va="top",
                 transform=axD.transAxes, linespacing=1.25)

    return axA, axB, axC, axD


# ---- paper figure (T_MAX = None) ---------------------------------------------------------------------------------
PAPER_RC = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.5, "lines.linewidth": 0.6, "axes.labelpad": 1.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "pdf.fonttype": 42, "ps.fonttype": 42,          # editable text in the PDF
}


def _gfmt(v, _pos=None):
    """Tick label without trailing zeros: 0.02, 0, -0.02 (not 0.00)."""
    return f"{v:.6g}".replace("-", "\u2212") if abs(v) > 1e-12 else "0"


from matplotlib.ticker import FuncFormatter as _FuncFormatter
_GFMT = _FuncFormatter(_gfmt)


def _sym_ticks(hi, frac=0.8):
    """Three ticks -a, 0, a with a round number a <= frac * hi (for a range symmetric about 0)."""
    x = frac * hi
    e = np.floor(np.log10(x))
    m = x / 10 ** e
    a = (5.0 if m >= 5 else 2.0 if m >= 2 else 1.0) * 10 ** e
    return np.array([-a, 0.0, a])


def _union_bounds(bounds, k):
    return float(min(b[k][0] for b in bounds)), float(max(b[k][1] for b in bounds))


def _inner_ticks(lo, hi, nbins, margin=0.1):
    """Round tick values kept away from the panel edges (adjacent panels then never print '5 -5' side by side)."""
    from matplotlib.ticker import MaxNLocator
    span = hi - lo
    t = MaxNLocator(nbins, steps=[1, 2, 5, 10]).tick_values(lo + margin * span, hi - margin * span)
    return t[(t >= lo + margin * span - 1e-12) & (t <= hi - margin * span + 1e-12)]


def station_figure_paper(res, paths, width=None, height=None, dpi=400):
    """
    Station figure for a paper (T_MAX = None): white, exactly `width` x `height` inches (default PAPER_FIG_*: full
    text width x upper half of a page), text PAPER_FONT_PT at that size.  Stations are columns; rows: 3-D packet
    (|psi| = 35 %, 65 % isosurfaces), Re psi in the orbital plane, the intensity |psi|^2 across the motion at the
    peak (|psi|^2 rather than |psi|: the faint edge of the finite ray lattice, ~8 % in |psi|, then disappears; the
    rms sizes of the table are intensity-weighted too), and a small table.  The 3-D and cross-section rows share ONE
    scale, so growth / shear between stations is seen as such; the Re psi row shares the in-plane scale but each
    panel has its own range along the ray (the pulse length varies ~10x between stations in the medium, and the
    fringes must stay readable).  The colours of each panel are normalised to that panel's peak.  Saved to every path of `paths` (PNG at `dpi`, PDF
    with the images rasterised at `dpi` and the text and lines as vectors).
    """
    from matplotlib.patches import Patch
    from matplotlib.colors import LinearSegmentedColormap
    views, meta, setup = res["views"], res["meta"], res["setup"]
    n = len(views)
    W = float(width or PAPER_FIG_WIDTH_IN)
    H = float(height or PAPER_FIG_HEIGHT_IN)

    def sym(k, key="bnd"):                        # shared range, symmetric about the central ray (xi = 0)
        lo, hi = _union_bounds([v[key] for v in views], k)
        a = max(-lo, hi)
        return -a, a
    r_par, r_in, r_out = sym(0), sym(1), sym(2)
    b3 = [sym(k, "bnd3d") for k in range(3)]

    # ---- text sizes and layout, in points / inches (the margins that hold text scale with the font) ----
    F = float(PAPER_FONT_PT)
    sc = F / 7.5
    f_head, f_txt, f_tick, f_small = F + 0.5, F - 0.5, F - 1.0, F - 1.5
    rc = dict(PAPER_RC)
    rc.update({"font.size": F, "axes.labelsize": F, "xtick.labelsize": f_tick, "ytick.labelsize": f_tick})
    left, right, gap = 0.47 * sc, 0.52 * sc, 0.07  # margins: y labels | colour bars ; gap between columns
    head, gap_x, tab_h, bottom = 0.47 * sc, 0.31 * sc, 0.47 * sc, 0.03
    row_dy = 0.105 * sc                           # table line spacing
    col_w = (W - left - right - (n - 1) * gap) / n
    narrow = col_w < 1.0 * sc                     # many stations: the physical time gets its own header line
    if narrow:
        head += 0.13 * sc
    # cross-section drawn with equal axes: its height follows the shared in-plane : out-of-plane range (capped;
    # beyond the cap the in-plane range is widened instead)
    h_cs = col_w * float(np.clip(r_out[1] / r_in[1], 0.3, 1.0))
    h_cap = 0.22 * H
    if h_cs > h_cap:
        r_in = (-r_out[1] * col_w / h_cap, r_out[1] * col_w / h_cap)
        h_cs = h_cap
    rest = H - head - 2 * gap_x - tab_h - bottom - h_cs
    h3, h_re = 0.36 * rest, 0.64 * rest
    # Re psi panels: own along-ray range per station (symmetric about the carrier), shared in-plane range
    r_par_st = [(-max(-v["bnd"][0][0], v["bnd"][0][1]), max(-v["bnd"][0][0], v["bnd"][0][1])) for v in views]
    # too many fringes to print (holes much larger than the 2.5 um device): zoom on the peak
    zooms = []
    for i, (v, m) in enumerate(zip(views, meta)):
        lo_, hi_, z_ = fringe_window(v, m.get("lam_fringe_expected"), *r_par_st[i], PAPER_MAX_FRINGES)
        r_par_st[i] = (lo_, hi_)
        zooms.append(z_)
    y3 = H - head - h3                            # bottom edges of the rows
    y_re = y3 - h_re
    y_cs = y_re - gap_x - h_cs
    y_tab = y_cs - gap_x
    x_col = [left + i * (col_w + gap) for i in range(n)]
    x_mid = 0.5 * (left + x_col[-1] + col_w)

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    # both colour maps white at zero (print); the cross-section shows the intensity |psi|^2
    cmap_re = plt.get_cmap("RdBu_r")
    mg = plt.get_cmap("magma")
    cmap_cs = LinearSegmentedColormap.from_list("white_magma", ["#ffffff"] + [mg(x) for x in (0.92, 0.75, 0.55,
                                                                                              0.33, 0.1)])
    iso_cols = [plt.get_cmap("magma")(0.25 + 0.6 * lv) for lv in (0.35, 0.65)]
    iso_alpha = (0.28, 0.75)
    focal_mark = {"past": "†", "inside": "‡"}
    flagged = set()
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        for i, (v, m) in enumerate(zip(views, meta)):
            g = v["grid"]
            x0 = x_col[i]
            first = i == 0

            # ---- header ----
            mark = focal_mark.get(m.get("focal"), "")
            if mark:
                flagged.add(m["focal"])
            role = "  (periapsis)" if m.get("periapsis") else ""
            xc = (x0 + 0.5 * col_w) / W
            fig.text(xc, 1.0 - 0.04 / H, f"S{i + 1}{mark}{role}", ha="center", va="top", fontsize=f_head,
                     fontweight="bold")
            fig.text(xc, 1.0 - (0.04 + 0.145 * sc) / H, rf"$r = {m['r']:.2f}\,M$", ha="center", va="top",
                     fontsize=f_txt)
            fig.text(xc, 1.0 - (0.04 + 0.275 * sc) / H, rf"$t_* = {m['t']:.1f}\,M$" + ("\n" if narrow else "  ")
                     + f"({fmt_time(m['t'], setup.M_um)})", ha="center", va="top", fontsize=f_txt, linespacing=1.3)

            # ---- 3-D packet (same scale in every column) ----
            ax3 = fig.add_axes(rect(x0 - 0.06, y3, col_w + 0.12, h3), projection="3d")
            ax3.set_facecolor("none")
            draw_isosurface(ax3, dict(v, bnd3d=b3), alphas=iso_alpha, zoom=1.85, shade=True)
            for c in ax3.collections:
                c.set_rasterized(True)
            ax3.set_axis_off()
            ax3.view_init(elev=22, azim=-58)

            # ---- Re psi in the orbital plane ----
            ax = fig.add_axes(rect(x0, y_re, col_w, h_re))
            ax.set_facecolor(cmap_re(0.5))
            im_re = ax.imshow(v["slice_re"].T, origin="lower", cmap=cmap_re, vmin=-1, vmax=1,
                              extent=[g.lo[0], g.hi[0], g.lo[1], g.hi[1]], aspect="auto", interpolation="bilinear")
            env = v["slice_env"].T
            if max(env.shape) > 400:
                from scipy.ndimage import gaussian_filter
                env = gaussian_filter(env, 1.5)
            if env.max() > 0:
                ax.contour(np.linspace(g.lo[0], g.hi[0], g.n[0]), np.linspace(g.lo[1], g.hi[1], g.n[1]),
                           env / env.max(), levels=[0.35, 0.65], colors="k", linewidths=0.4, alpha=0.75)
            ax.set_xlim(*r_par_st[i]); ax.set_ylim(*r_in)
            ax.set_xticks(_inner_ticks(*r_par_st[i], 3)); ax.set_yticks(_inner_ticks(*r_in, 5, 0.05))
            ax.xaxis.set_major_formatter(_GFMT); ax.yaxis.set_major_formatter(_GFMT)
            if zooms[i] > 1.01:                       # fringes too dense for the full pulse: zoomed on its peak
                from matplotlib import patheffects as _pe
                ax.text(0.04, 0.96, f"zoom \u00d7{zooms[i]:.0f}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=f_small, path_effects=[_pe.withStroke(linewidth=2.0, foreground="white")])
            if first:
                ax.set_ylabel(r"in-plane  $\xi_{\rm in}/M$")
            else:
                ax.tick_params(labelleft=False)

            # ---- intensity across the motion, at the peak ----
            ax = fig.add_axes(rect(x0, y_cs, col_w, h_cs))
            ax.set_facecolor(cmap_cs(0.0))
            ax.tick_params(top=False, right=False)
            cs = v["cross"].T.astype(np.float64) ** 2
            im_cs = ax.imshow(cs / (cs.max() or 1.0), origin="lower", cmap=cmap_cs, vmin=0, vmax=1,
                              extent=[g.lo[1], g.hi[1], g.lo[2], g.hi[2]], aspect="equal", interpolation="bilinear")
            ax.set_xlim(*r_in); ax.set_ylim(*r_out)
            ax.set_xticks(_sym_ticks(r_in[1])); ax.set_yticks(_inner_ticks(*r_out, 3, 0.05))
            ax.xaxis.set_major_formatter(_GFMT); ax.yaxis.set_major_formatter(_GFMT)
            if first:
                ax.set_ylabel(r"out-of-plane  $\xi_{\rm out}/M$" if h_cs > 0.65 else r"$\xi_{\rm out}/M$")
            else:
                ax.tick_params(labelleft=False)

            # ---- table ----
            vals = (f"{m['rms'][0]:.3f}", f"{m['rms'][1]:.3f}", f"{m['rms'][2]:.3f}",
                    f"{m.get('duration_ratio_front', m['duration_ratio']):.2f}")
            for j, s in enumerate(vals):
                fig.text(xc, (y_tab - 0.05 - j * row_dy) / H, s, ha="center", va="top", fontsize=f_txt)

        # ---- shared annotations: axis names, colour bars, table labels ----
        fig.text(x_mid / W, (y_re - 0.165 * sc) / H, r"along the ray  $\xi_\parallel/M$   (own range in each panel; "
                 r"in-plane axis shared)", ha="center", va="top")
        fig.text(x_mid / W, (y_cs - 0.165 * sc) / H, r"in-plane  $\xi_{\rm in}/M$", ha="center", va="top")
        xb = W - right + 0.07 * sc
        for im, y, h, ticks, lab in ((im_re, y_re, h_re, [-1, 0, 1], r"${\rm Re}\,\psi$"),
                                     (im_cs, y_cs, h_cs, [0, 0.5, 1], r"$|\psi|^2$")):
            hb = min(h, 1.0) * 0.92
            cax = fig.add_axes(rect(xb, y + 0.5 * (h - hb), 0.07 * sc, hb))
            cb = fig.colorbar(im, cax=cax, ticks=ticks)
            cb.outline.set_linewidth(0.4)
            cb.ax.tick_params(width=0.4, length=1.5, pad=1.0, labelsize=f_small)
            cb.set_label(lab, fontsize=f_txt, labelpad=1.5)
        fig.legend(handles=[Patch(facecolor=c, alpha=a, edgecolor="none") for c, a in zip(iso_cols, iso_alpha)],
                   labels=["35 %", "65 %"], title=r"$|\psi|$ / max", loc="center left", frameon=False,
                   bbox_to_anchor=((W - right + 0.02) / W, (y3 + 0.5 * h3) / H), fontsize=f_tick, title_fontsize=f_tick,
                   handlelength=1.1, handleheight=0.9, handletextpad=0.4, borderaxespad=0.0)
        fig.add_artist(plt.Line2D([0.03, (W - right) / W], [(y_tab - 0.02) / H] * 2, color="0.75", lw=0.4,
                                  transform=fig.transFigure))
        for j, s in enumerate((r"$\sigma_L/M$", r"$\sigma_W/M$", r"$\sigma_H/M$",
                               r"$\tau/\tau_0$")):
            fig.text((left - 0.04) / W, (y_tab - 0.05 - j * row_dy) / H, s, ha="right", va="top", fontsize=f_txt)
        notes = []
        if "past" in flagged:
            notes.append("† past the\n   focal line")
        if "inside" in flagged:
            notes.append("‡ focal line\n   in packet")
        if notes:
            fig.text((W - right + 0.04) / W, (y_tab - 0.05) / H, "\n".join(notes), ha="left", va="top",
                     fontsize=f_small, linespacing=1.15)
        # orientation key of the 3-D row, in the left margin (same viewing angle as the panels)
        axk = fig.add_axes(rect(0.03, y3 + 0.5 * h3 - 0.4, left, 0.8), projection="3d")
        axk.set_axis_off()
        axk.set_xlim(0, 1); axk.set_ylim(0, 1); axk.set_zlim(0, 1)
        axk.view_init(elev=22, azim=-58)
        for k, lab in enumerate((r"$\xi_\parallel$", r"$\xi_{\rm in}$", r"$\xi_{\rm out}$")):
            d = np.zeros(3)
            d[k] = 0.75
            axk.quiver(0.1, 0.1, 0.1, *d, color="0.2", lw=0.6, arrow_length_ratio=0.25)
            axk.text(*(0.1 + 1.28 * d), lab, fontsize=f_tick, ha="center", va="center")
        engine = "GR" if res["engine"] == "gr" else "optical\nanalogue"
        fig.text(0.04 / W, 1.0 - 0.04 / H, engine, ha="left", va="top", fontsize=f_head, fontweight="bold",
                 linespacing=1.0)
        for p in paths:
            fig.savefig(p, dpi=dpi)
        plt.close(fig)
    return list(paths)


def overview(res, title, subtitle, lim=None, blowup=1.0, r_h=2.0, r_ph=3.0):
    """Two views of the whole run: 3-D scene (left) and the orbital plane seen from above (right)."""
    grids, views, meta, setup, cfg = res["grids"], res["views"], res["meta"], res["setup"], res["cfg"]
    Xc = res["Xc"]
    if cfg.t_max is not None:                                      # the run ends at T_MAX: so does the drawn path
        Xc = Xc[res["tg"] <= cfg.t_max + 1e-9]
    cen = np.array([g.centre for g in grids])
    r_max = float(np.max(np.linalg.norm(cen, axis=1))) if len(cen) else 0.0
    if lim is None:
        lim = float(max(12.0, 1.25 * cfg.station_window * setup.b, 1.12 * r_max + 4.0))
    fig = plt.figure(figsize=(21, 10.2))
    fig.patch.set_facecolor(BG)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.16, left=0.01, right=0.98, top=0.86,
                  bottom=0.06)
    local = [v["iso50"] for v in views]                           # isosurfaces in each packet's local frame
    rw = cfg.station_window * setup.b
    xy = np.vstack([Xc[:, :2], cen[:, :2]]) if len(cen) else Xc[:, :2]
    xy = xy[(np.abs(xy) < 1.3 * lim).all(axis=1)]
    span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 2 * rw)
    # magnification of the drawn packets: cfg.blowup, reduced if the largest packet would cover > 18 % of the scene
    size = max([np.ptp(v_, axis=0).max() for ms in local for v_, f in ms] + [1e-9])
    blowup = float(max(1.0, min(blowup, 0.18 * span / size)))
    meshes = [[(g.centre + blowup * (v_ @ g.frame), f) for v_, f in ms] for g, ms in zip(grids, local)]
    col_packet = plt.get_cmap("magma")(0.78)
    # label of every station, beside its packet on the side away from the hole
    lab_xy = []
    for g, ms in zip(grids, meshes):
        c = g.centre[:2]
        t = g.frame[0][:2] / (np.linalg.norm(g.frame[0][:2]) or 1.0)
        nrm = np.array([-t[1], t[0]])
        if nrm @ c < 0:
            nrm = -nrm
        reach = max([float(np.max((w[:, :2] - c) @ nrm)) for w, f in ms] + [0.0])
        p_lab = c + (reach + 0.07 * span) * nrm
        if lab_xy and np.linalg.norm(p_lab - lab_xy[-1]) < 0.085 * span:      # crowded: stagger outwards
            p_lab = p_lab + 0.075 * span * nrm
            if len(lab_xy) > 1 and np.linalg.norm(p_lab - lab_xy[-2]) < 0.085 * span:
                p_lab = c + (reach + 0.07 * span) * nrm
        lab_xy.append(p_lab)
    lab_xy = np.array(lab_xy) if lab_xy else np.zeros((0, 2))
    allxy = np.vstack([xy] + [w[:, :2] for ms in meshes for w, f in ms] + [lab_xy])
    pad = 0.06 * span
    x0, x1 = min(allxy[:, 0].min(), -rw) - pad, max(allxy[:, 0].max(), rw) + pad
    y0, y1 = min(allxy[:, 1].min(), -rw) - pad, max(allxy[:, 1].max(), rw) + pad
    zh = 0.13 * max(x1 - x0, y1 - y0)

    # ---- 3-D scene ------------------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    _dark(ax, True)
    ax.xaxis.set_tick_params(labelsize=FS["tick"]); ax.yaxis.set_tick_params(labelsize=FS["tick"])
    ax.zaxis.set_tick_params(labelsize=FS["tick"])
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    xs = r_h * np.outer(np.cos(u), np.sin(v))
    ys = r_h * np.outer(np.sin(u), np.sin(v))
    zs = r_h * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color="black", alpha=1.0, linewidth=0, shade=False, zorder=1)
    ax.plot_wireframe(xs * r_ph / r_h, ys * r_ph / r_h, zs * r_ph / r_h, color=PH_COL, alpha=0.3,
                      linewidth=0.5, rstride=6, cstride=6)
    keep = (Xc[:, 0] > x0) & (Xc[:, 0] < x1) & (Xc[:, 1] > y0) & (Xc[:, 1] < y1)
    ax.plot(Xc[keep, 0], Xc[keep, 1], Xc[keep, 2], color=ACCENT, lw=2.0, alpha=0.9, label="central ray / geodesic")
    R_e = res.get("r_edge")
    edge_lab = None
    if R_e is not None:
        edge_lab = ("device edge R = %g M" if res["engine"] == "optical" else "flat spacetime for r > %g M") % R_e
        ph_ = np.linspace(0.0, 2.0 * np.pi, 361)
        ex, ey = R_e * np.cos(ph_), R_e * np.sin(ph_)
        vis = (ex > x0) & (ex < x1) & (ey > y0) & (ey < y1)
        ax.plot(np.where(vis, ex, np.nan), np.where(vis, ey, np.nan), 0 * ex, color=EDGE_COL, lw=1.2, ls="--",
                alpha=0.8, label=edge_lab)
    for gi, ms in enumerate(meshes):
        for w, f in ms:
            if f is not None:
                mesh = Poly3DCollection(w[f], alpha=0.6, linewidths=0)
                mesh.set_facecolor(col_packet)
                ax.add_collection3d(mesh)
            else:
                ax.scatter(w[:, 0], w[:, 1], w[:, 2], color=col_packet, alpha=0.7, s=5, linewidths=0)
        c = grids[gi].centre
        ax.text(c[0], c[1], c[2] + 0.12 * zh, f"S{gi + 1}", color=ACCENT, fontsize=FS["station"],
                fontweight="bold", ha="center")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(-zh, zh)
    try:
        ax.set_box_aspect((x1 - x0, y1 - y0, 2 * zh), zoom=1.12)
    except TypeError:
        ax.set_box_aspect((x1 - x0, y1 - y0, 2 * zh))
    for setlab, s_, lp in ((ax.set_xlabel, "x / M", 12), (ax.set_ylabel, "y / M", 12), (ax.set_zlabel, "z / M", 6)):
        setlab(s_, fontsize=FS["label"] + 1, color=FG, labelpad=lp)
    ax.view_init(elev=26, azim=-62)
    leg = ax.legend(loc="upper left", fontsize=FS["legend"], facecolor=BG, edgecolor=_ink(0.2))
    for t in leg.get_texts():
        t.set_color(FG)

    # ---- orbital plane, from above ---------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _dark(ax2)
    ax2.tick_params(labelsize=FS["tick"] + 0.5)
    from matplotlib.patches import Circle
    from matplotlib.collections import PolyCollection
    ax2.add_patch(Circle((0, 0), r_h, facecolor="black", edgecolor=FG, lw=1.2, zorder=3))
    ax2.add_patch(Circle((0, 0), r_ph, facecolor="none", edgecolor=PH_COL, lw=1.2, ls="--", zorder=3))
    ax2.add_patch(Circle((0, 0), rw, facecolor="none", edgecolor=_ink(0.28), lw=1.0, ls=":", zorder=1))
    ax2.text(rw / np.sqrt(2), -rw / np.sqrt(2), f"  lens region r < {rw:.0f} M", color=FG2,
             fontsize=FS["tick"] + 0.5, va="top", ha="left")
    if R_e is not None:
        ax2.add_patch(Circle((0, 0), R_e, facecolor="none", edgecolor=EDGE_COL, lw=1.3, ls="--", zorder=1))
        a_ = np.radians(-60.0)
        ax2.text(R_e * np.cos(a_), R_e * np.sin(a_), "  " + edge_lab, color=EDGE_COL, fontsize=FS["tick"] + 0.5,
                 va="top", ha="left", clip_on=True)
    if res.get("x_face") is not None and x0 < res["x_face"] < x1:
        xf = res["x_face"]
        ax2.plot([xf, xf], [y0, y1], color=EDGE_COL, lw=1.0, ls=":", zorder=1)
        ax2.text(xf, y0 + 0.03 * (y1 - y0), " dispersion starts\n (flat entrance face)", color=EDGE_COL,
                 fontsize=FS["tick"], va="bottom", ha="left")
    ax2.plot(Xc[keep, 0], Xc[keep, 1], color=ACCENT, lw=2.0, alpha=0.9, zorder=2)
    for gi, ms in enumerate(meshes):
        for w, f in ms:
            if f is not None:
                ax2.add_collection(PolyCollection(w[f][:, :, :2], facecolors=col_packet, edgecolors="none",
                                                  alpha=0.35, zorder=4))
            else:
                ax2.scatter(w[:, 0], w[:, 1], color=col_packet, s=3, alpha=0.5, linewidths=0, zorder=4)
        m = meta[gi]
        ax2.annotate(f"S{gi + 1}\n{m['t']:.0f} M", xy=grids[gi].centre[:2], xytext=lab_xy[gi], color=ACCENT,
                     fontsize=FS["station"], fontweight="bold", ha="center", va="center", zorder=5,
                     arrowprops=dict(arrowstyle="-", color=ACCENT, alpha=0.6, lw=0.9))
    ax2.set_xlim(x0, x1); ax2.set_ylim(y0, y1)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x / M", fontsize=FS["label"] + 1)
    ax2.set_ylabel("y / M", fontsize=FS["label"] + 1)
    ax2.grid(True, color=_ink(0.07), lw=0.6)
    ax2.set_title("orbital plane (z = 0), seen from above      labels: station, t* [M]", color=FG,
                  fontsize=FS["colhead"] + 1, fontweight="bold", pad=8)

    fig.text(0.5, 0.975, title, color=FG, fontsize=FS["suptitle"], fontweight="bold", ha="center", va="top")
    fig.text(0.5, 0.925, subtitle + f"     |     packets drawn x{blowup:.2g} (isosurface |ψ| = 50 %)", color=FG2,
             fontsize=FS["subtitle"], ha="center", va="top")
    return fig


# =====================================================================
#  PART 4 -- driver
# =====================================================================
# Resolution follows the wavelength: lengths are in units of M, so a hole 10x larger in micrometres has a carrier
# wavelength 10x shorter in units of M and needs a 10x finer voxel to resolve the same fringes.
VOXELS_PER_LAMBDA0 = 8.8      # voxel h = lambda0 / this (in units of M): 0.025 M for the 2.5 um device (lambda0 = 0.22 M)
BLOWUP_REF = 2.0              # overview: packets drawn x this for a packet 0.6 M wide (1.5 um in the 2.5 um device),
                              #   inversely proportional to the packet width in M otherwise (capped at 18 % of the scene)


class Config:
    """Numerical (not physical) parameters."""
    n_sigma = 3.2            # lattice half-extent in units of sigma_perp (intensity)
    station_window = 1.5     # stations span the stretch of the path with r < station_window * b
    n_stations = 5
    half_par_max = 14.0      # cap on the along-ray half-box of the lens stations [M]
    half_par_max_late = 45.0 # cap on the along-ray box of the late stations (each side) [M]
    n_lam = 0                # 0 = automatic (alias period > box)
    n_lam_min = 40
    h = None                 # voxel [M]; None = automatic, lambda0 / VOXELS_PER_LAMBDA0 for each task (0.025 M for the
                             #   2.5 um device); keep lambda_min/(local n)/h >~ 4
    sigma_k_frac = 0.75      # deposition kernel width, in voxels
    ray_spacing_frac = 1.8   # fine ray spacing, in kernel widths
    refine = 3               # coarse lattice spacing = refine * fine_spacing at launch
    max_refine = 16          # cap of the adaptive per-station refinement (per axis)
    ds_mid = 0.05
    ds_far = 0.25
    kernel_comp = True       # undo the low-pass of the deposition kernel
    jacobian = True          # True: amplitude ~ 1/sqrt(J) (geometric optics).  False: legacy weights (amplitude ~ 1/J)
    maslov = True            # -pi/2 phase on rays past the out-of-plane focal line (only acts on such rays)
    trim_steps = True        # deposit only the steps that can reach the box (same field, faster)
    per_colour = False       # True: old colour-by-colour loop (verification; slow)
    norm_p0 = P0_NORM        # None / inf: n_eff(infinity) = 1
    r_edge = R_EDGE          # edge of the optical device [M] (uniform non-dispersive medium outside); None = previous model
    gr_flat_outside = GR_FLAT_OUTSIDE   # GR: flat spacetime for r > r_edge
    normalization = NORMALIZATION       # False: no edge; the packet is created at r = r_edge instead (see main)
    cauchy_A = CAUCHY_A
    cauchy_B = CAUCHY_B_NM2
    blowup = None            # overview magnification of the packets; None = automatic (BLOWUP_REF, see above)
    t_max = T_MAX            # None: lens-region stations only.  Number: follow the packet up to t* = t_max [M]
    n_late = N_STATIONS_LATE # stations added between the lens region and t_max
    max_voxels = 1.5e8       # budget for ONE late-station box (~4 GB peak); lens boxes are never touched
    late_vox_per_lambda = 3.0  # large late boxes (> late_coarse_above voxels at h) use a voxel of 1/3 of the shortest
                               #   local wavelength (>= h): checked on the optical lens stations, RMS sizes / durations
                               #   then differ from h = 0.025 M by <= 0.6 %, for ~3x less work; 0 = keep h
    late_coarse_above = 2.5e7  # small late boxes (all of GR's) keep h: the short GR pulse needs the finer voxel
    min_vox_per_lambda = 2.6 # a late box may be coarsened down to this many voxels per shortest local wavelength

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(Config, k):
                raise KeyError(k)
            setattr(self, k, v)

    @property
    def sigma_k(self):
        return self.sigma_k_frac * self.h

    @property
    def ds_near(self):
        return self.sigma_k

    @property
    def fine_spacing(self):
        return self.ray_spacing_frac * self.sigma_k

    @property
    def coarse_spacing(self):
        return self.refine * self.fine_spacing


def _radii(setup, cfg):
    rw = cfg.station_window * setup.b
    return rw, rw + 8.0, rw + cfg.half_par_max + 4.0          # window, r_mid, r_exit


def _engine_time(t_group, engine, medium, setup):
    """Carrier group time t* -> the time variable the tracers integrate (GR: coordinate time; medium: tau).
    With a device edge t* = G0 tau + (Gg0 - G0) tau_d >= G0 tau, so t*/G0 is a safe upper bound for tau (the tracers
    use it as a stopping time)."""
    if engine == "gr":
        return float(t_group)
    if medium.R is not None:
        return float(t_group) / medium.G0
    return float(t_group) / float(medium.Gg(setup.lam0))


def _launch_rays(setup, engine, medium, eta, zeta):
    """Start points/directions of rays with launch offsets (eta in-plane, zeta out-of-plane) from the central ray."""
    by, bz = setup.b + eta, zeta
    rho_t = np.hypot(by, bz)
    rho = _calibrate_offsets(rho_t, setup.r_launch, engine, medium)
    sc = np.where(rho_t > 0, rho / np.maximum(rho_t, 1e-30), 1.0)
    X0 = np.column_stack([np.full(len(eta), -setup.r_launch), by * sc, bz * sc])
    D0 = np.tile(np.array([1.0, 0.0, 0.0]), (len(eta), 1))
    return X0, D0


def _trace_few(setup, cfg, engine, medium, X0, D0, t_group_stop=None):
    """Trace a handful of rays with the coarse (central-ray) step sizes; to the default exit radius, or -- when
    t_group_stop is given -- until the carrier group time t_group_stop, wherever the rays are by then."""
    rw, r_mid, r_exit = _radii(setup, cfg)
    kw = dict(ds_fine=cfg.ds_mid, ds_mid=cfg.ds_mid, ds_far=cfg.ds_far, r_fine=r_mid, r_exit=r_exit,
              record_centres=None)
    if t_group_stop is not None:
        kw.update(r_exit=np.inf, t_stop=_engine_time(t_group_stop, engine, medium, setup))
    if engine == "gr":
        return trace_gr_bundle(X0, D0, spacetime=medium, **kw)
    return trace_optical_bundle(medium, X0, D0, 1.0, 1.0, record_radius=1e9, **kw)


def central_ray(setup, cfg, engine, medium=None, t_group_stop=None):
    bd = make_bundle(setup.b, 1e-9, setup.r_launch, 0.0, 1.0, engine, medium)
    S, Tp, Tg, alive = _trace_few(setup, cfg, engine, medium, bd["X0"], bd["D0"], t_group_stop)
    if engine == "gr":
        tau, tg = Tp[:, 0], Tg[:, 0]
    elif medium.R is not None:
        tau = Tp[:, 0]
        tg = medium.group_time(tau, Tg[:, 0])                # group time of the carrier colour
    else:
        tau = Tp[:, 0]
        tg = float(medium.Gg(setup.lam0)) * tau              # group time of the carrier colour
    if not alive[0]:
        raise RuntimeError("the central ray was captured; increase b")
    return S[:, 0, :].astype(float), tau.astype(float), tg.astype(float)


def timeline(setup, cfg, engine, medium, Xc, tg_arr):
    """Key instants along the central ray (carrier group time t*): entry into / exit from the lens region,
    periapsis, and the out-of-plane focal line (a paraxial out-of-plane neighbour crosses the orbital plane z = 0,
    i.e. the packet's rays reach the symmetry axis behind the hole)."""
    rw = cfg.station_window * setup.b
    r = np.linalg.norm(Xc, axis=1)
    i_peri = int(np.argmin(r))
    inside = np.flatnonzero(r < rw)
    out = dict(r_window=rw, t_peri=float(tg_arr[i_peri]), r_peri=float(r[i_peri]),
               t_entry=float(tg_arr[inside[0]]) if inside.size else None,
               t_exit=float(tg_arr[inside[-1]]) if inside.size else None, t_focus=None, r_focus=None)
    t_look = max(cfg.t_max or 0.0, out["t_peri"] + 1.5 * setup.b ** 2 + 50.0)
    X0, D0 = _launch_rays(setup, engine, medium, np.array([0.0]), np.array([0.05 * setup.sigma_perp]))
    S, Tp, Tq, _ = _trace_few(setup, cfg, engine, medium, X0, D0, t_group_stop=t_look)
    z = S[:, 0, 2].astype(float)
    k = np.flatnonzero(np.isfinite(z[:-1]) & np.isfinite(z[1:]) & (z[:-1] > 0) & (z[1:] <= 0))
    if k.size:
        k = int(k[0])
        w = z[k] / (z[k] - z[k + 1])
        t_eng = Tp[k, 0] + w * (Tp[k + 1, 0] - Tp[k, 0])
        if engine == "gr":
            out["t_focus"] = float(t_eng)
        elif medium.R is not None:
            out["t_focus"] = float(medium.group_time(t_eng, Tq[k, 0] + w * (Tq[k + 1, 0] - Tq[k, 0])))
        else:
            out["t_focus"] = float(t_eng * float(medium.Gg(setup.lam0)))
        out["r_focus"] = float(np.linalg.norm(S[k, 0] + w * (S[k + 1, 0] - S[k, 0])))
    # crossings of the device edge / flat-space boundary R (first entry, last exit) by the central ray
    R = getattr(medium, "R", None)
    out["R_edge"], out["t_edge_in"], out["t_edge_out"] = R, None, None
    if R is not None:
        ins = np.flatnonzero(r < R)
        if ins.size:
            out["t_edge_in"] = float(tg_arr[ins[0]])
            if ins[-1] < len(r) - 1:
                out["t_edge_out"] = float(tg_arr[ins[-1]])
    return out


def perp_extents(setup, cfg, engine, medium, meta, t_group_stop=None):
    """
    Half extents (in-plane, out-of-plane) the lattice will occupy at every station, from five pre-traced rays
    (centre + the four lattice-edge rays): lensing stretches the packet in-plane and squeezes it out of plane,
    and a box sized from the unlensed packet would clip it and bias the moments.
    """
    L = cfg.n_sigma * setup.sigma_perp
    eta = np.array([0.0, L, -L, 0.0, 0.0])
    zeta = np.array([0.0, 0.0, 0.0, L, -L])
    X0, D0 = _launch_rays(setup, engine, medium, eta, zeta)
    S = _trace_few(setup, cfg, engine, medium, X0, D0, t_group_stop)[0]
    out = []
    for m in meta:
        c, fr = np.array(m["centre"]), m["frame"]
        e_in = e_out = 0.0
        s_lo = s_hi = 0.0                       # signed in-plane offsets of the edge rays
        for e in range(1, 5):
            P = S[:, e, :].astype(float)
            d = (P - c) @ fr[0]
            idx = np.flatnonzero(np.isfinite(d[:-1]) & np.isfinite(d[1:]) & (d[:-1] <= 0) & (d[1:] > 0))
            if idx.size == 0:
                continue
            tt = -d[idx] / (d[idx + 1] - d[idx])
            Xs = P[idx] + tt[:, None] * (P[idx + 1] - P[idx])
            # the plane through the station can be crossed again far away on a curved path: take the crossing
            # nearest to the station centre
            X = Xs[int(np.argmin(np.linalg.norm(Xs - c, axis=1)))]
            e_in, e_out = max(e_in, abs((X - c) @ fr[1])), max(e_out, abs((X - c) @ fr[2]))
            s_lo, s_hi = min(s_lo, (X - c) @ fr[1]), max(s_hi, (X - c) @ fr[1])
        hin = max(1.1 * L, 1.15 * e_in + 3 * cfg.h)
        hout = max(1.1 * L, 1.15 * e_out + 3 * cfg.h)
        if m.get("kind") == "late":
            # past the lens the packet keeps diverging in-plane: the far end of a long (dispersed) box sees a wider
            # packet than the station plane, by ~ half_par / distance from the hole
            f = 1.15 * (1.0 + m["half_par"] / max(m["r"], 1.0))
            m["margin_factor"] = f
            m["in_range"] = (float(min(f * s_lo - 3 * cfg.h, -0.6 * L)), float(max(f * s_hi + 3 * cfg.h, 0.6 * L)))
            hout = max(1.1 * L, f * e_out + 3 * cfg.h)
        out.append((float(hin), float(hout)))
    return out


def fit_late_boxes(setup, cfg, meta, ext, G_max):
    """
    Voxel budget.  A LENS station keeps the voxel h unless its box exceeds cfg.max_voxels (never for the 2.5 um device;
    possible for a much larger hole, whose automatic voxel is then very fine in units of M): it then gets a coarser
    voxel, down to cfg.min_vox_per_lambda voxels per shortest local wavelength.  A LATE box larger than cfg.max_voxels
      1. gets a coarser voxel, down to cfg.min_vox_per_lambda voxels per shortest local wavelength (fringes still
         resolved; the kernel compensation of the bluest 1 % of the spectrum is then slightly capped);
      2. if still too large, loses in-plane margin, but keeps the rays launched within 3.0 sigma of the packet axis
         (the in-plane RMS is then underestimated by <= ~1.3 %, printed);
      3. only then is it shortened along the ray (the dispersed tails are cut: flagged as CLIPPED).
    Returns the voxel size of every station and the (possibly trimmed) transverse half extents.
    """
    hs, ext_out = [], []
    for m, (hin, hout) in zip(meta, ext):
        h_s = cfg.h
        m["trim"] = 1.0
        m["trim_par"] = 1.0
        if m["kind"] != "late":
            # lens stations keep h unless the box would exceed the budget (only for holes much larger than the 2.5 um
            # device, whose voxel in units of M is then very fine): coarser voxel, down to cfg.min_vox_per_lambda
            lo, hi = par_extent(m)
            nv = (hi - lo) * (2 * hin) * (2 * hout) / h_s ** 3
            if nv > cfg.max_voxels * 1.03:
                lam_loc = setup.lam_lo / (m.get("G_max_loc", G_max) * m["n_loc"])
                h_res = max(h_s, lam_loc / cfg.min_vox_per_lambda)
                h_s = float(min(h_s * (nv / cfg.max_voxels) ** (1.0 / 3.0), h_res))
                nv = (hi - lo) * (2 * hin) * (2 * hout) / h_s ** 3
                if nv > cfg.max_voxels * 1.03:
                    m["over_budget"] = float(nv)
        if m["kind"] == "late":
            lo, hi = m["par_range"]
            ilo, ihi = m.get("in_range", (-hin, hin))
            lam_loc = setup.lam_lo / (m.get("G_max_loc", G_max) * m["n_loc"])
            if cfg.late_vox_per_lambda and (hi - lo) * (ihi - ilo) * (2 * hout) / h_s ** 3 > cfg.late_coarse_above:
                h_s = float(max(cfg.h, lam_loc / cfg.late_vox_per_lambda))
            nv = (hi - lo) * (ihi - ilo) * (2 * hout) / h_s ** 3
            if nv > cfg.max_voxels * 1.03:
                h_res = max(h_s, lam_loc / cfg.min_vox_per_lambda)
                h_s = float(min(h_s * (nv / cfg.max_voxels) ** (1.0 / 3.0), h_res))
                nv = (hi - lo) * (ihi - ilo) * (2 * hout) / h_s ** 3
                if nv > cfg.max_voxels * 1.03:
                    f = m.get("margin_factor", 1.0)
                    s_in = float(max(cfg.max_voxels / nv, 3.0 / (cfg.n_sigma * f)))
                    if s_in < 1.0:
                        ilo, ihi = ilo * s_in, ihi * s_in
                        m["in_range"] = (ilo, ihi)
                        hin = max(-ilo, ihi)
                        m["trim"] = s_in
                        m["in_cover_sigma"] = cfg.n_sigma * f * s_in
                        nv *= s_in
                    if nv > cfg.max_voxels * 1.03:
                        s_par = float(cfg.max_voxels / nv)
                        lo, hi = lo * s_par, hi * s_par
                        m["par_range"] = (lo, hi)
                        m["half_par"] = max(-lo, hi)
                        m["trim_par"] = s_par
        hs.append(h_s)
        ext_out.append((float(hin), float(hout)))
    return hs, ext_out


def _truncation_bias(a):
    """Relative RMS deficit of a Gaussian truncated at +-a sigma."""
    from math import erf, exp, pi, sqrt
    phi = exp(-0.5 * a * a) / sqrt(2 * pi)
    return 1.0 - sqrt(max(1.0 - 2.0 * a * phi / erf(a / sqrt(2.0)), 0.0))


def run(setup, cfg, engine, verbose=True):
    t_start = time.time()
    tag = engine.upper()
    if engine == "gr":
        medium = Schwarzschild(cfg.r_edge if (cfg.gr_flat_outside and cfg.r_edge is not None) else None)
        if medium.R is not None:
            print(f"[{tag}] GR_FLAT_OUTSIDE: spacetime is flat for r > {medium.R:g} M (the optical device's edge), "
                  f"Schwarzschild inside; E and L (impact parameter b) conserved across it")
    else:
        medium = FiniteIndexAnalogue(setup.b, cfg.cauchy_A, cfg.cauchy_B, setup.nm_per_M, cfg.norm_p0,
                                     r_device=cfg.r_edge, lam0=setup.lam0)
        G0, Gg0 = float(medium.G(setup.lam0)), float(medium.Gg(setup.lam0))
        n_inf = G0 / medium.n_ref
        print(f"[{tag}] index: n(P,lam) = n_eff(P)(A + B/lam^2), A = {cfg.cauchy_A}, B = {cfg.cauchy_B:.0f} nm^2, "
              f"b_inf = {setup.b:g} M, " + ("n_eff(P0=%g M) = 1" % medium.p0 if medium.p0 else "n_eff(infinity) = 1"))
        print(f"[{tag}] at {setup.lam0_nm:g} nm: A + B/lam0^2 = {G0:.4f}; n_eff(horizon) = {float(medium.n_eff(R_HORIZON)):.3f} "
              f"-> n(horizon) = {G0 * float(medium.n_eff(R_HORIZON)):.3f}"
              + (f";  far field n(infinity) = {n_inf:.3f}" if medium.R is None else ""))
        if medium.R is not None:
            print(f"[{tag}] device edge R_EDGE = {medium.R:g} M: for r > R the medium is uniform, n = {medium.n_out * G0:.4f} "
                  f"for every colour (no dispersion; = the profile's index at R for {setup.lam0_nm:g} nm), so the packet "
                  f"enters the device as launched; dispersion acts only inside, where the medium is the previous one")
            if medium.R >= setup.r_start:
                print(f"[{tag}] NOTE: R_EDGE >= start radius: the packet is launched inside the device")
            if medium.R < cfg.station_window * setup.b:
                print(f"[{tag}] NOTE: R_EDGE < 1.5 b = {cfg.station_window * setup.b:g} M: some lens-region stations "
                      f"lie in the uniform outer medium")
        elif n_inf < 1.0:
            print(f"[{tag}] WARNING: n(infinity) = {n_inf:.3f} < 1 and group index {Gg0 / medium.n_ref:.3f} < 1 in the ambient "
                  f"medium (b_inf = {setup.b:g} M >> P0 = {medium.p0:g} M).  Ray paths are unaffected (a constant factor cancels "
                  f"in grad ln n) but absolute delays/dispersion use a sub-vacuum ambient index; --norm inf avoids this.")
    Xc, tau_arr, tg_arr = central_ray(setup, cfg, engine, medium)
    if cfg.t_max is not None and tg_arr[-1] < cfg.t_max + 2.0:
        # follow the central ray beyond the lens region, up to T_MAX (same steps as above up to the old end point)
        Xc, tau_arr, tg_arr = central_ray(setup, cfg, engine, medium, t_group_stop=cfg.t_max + 2.0)
    Xc, tau_arr, tg_arr, idx, kinds = station_schedule(setup, cfg, Xc, tau_arr, tg_arr)
    meta = plan_stations(setup, cfg, engine, medium, Xc, tau_arr, tg_arr, idx, kinds)
    tl = timeline(setup, cfg, engine, medium, Xc, tg_arr)
    for m in meta:
        m["focal"] = "before"
    late = cfg.t_max is not None
    t_stop_group = None
    if late:
        t_stop_group = 1.05 * max(m["t"] for m in meta) + 5.0
    ext = perp_extents(setup, cfg, engine, medium, meta, t_stop_group)
    G_max = float(medium.G(setup.lam_lo)) if engine == "optical" else 1.0
    hs, ext = fit_late_boxes(setup, cfg, meta, ext, G_max)
    n_lam, P_req = choose_n_lam(setup, cfg, meta)
    lam, amp = gaussian_spectrum(setup.lam0, setup.lam_sigma, n_lam, setup.range_sigma)
    Gk = medium.G(lam) if engine == "optical" else np.ones_like(lam)
    device = engine == "optical" and medium.R is not None
    # phase factor of every colour AT each station: G_k inside the dispersive region, G0 for all outside the device
    Gk_st = [Gk if (not device or m["inside"]) else np.full_like(Gk, medium.G0) for m in meta]
    omega = 2.0 * np.pi / lam
    n_ph_max = max(float(np.max(G_)) * m["n_loc"] for m, G_ in zip(meta, Gk_st))
    grids = [LocalGrid(m["centre"], m["frame"], m["half_par"], hi, ho, h_s, m.get("par_range"), m.get("in_range"))
             for m, (hi, ho), h_s in zip(meta, ext, hs)]
    rec_R = [float(np.linalg.norm([m["half_par"], hi, ho]) + 3 * cfg.h) if m["kind"] != "late" else
             g.bounding_radius() + 3 * g.h for m, g, (hi, ho) in zip(meta, grids, ext)]
    centres = np.array([g.centre for g in grids])
    # fine ray step near each station: sigma_k of its grid (the default for lens stations, coarser for late boxes
    # whose voxel was coarsened -- fewer samples, same sampling quality relative to the kernel)
    ds_station = [cfg.ds_near if g.h == cfg.h else cfg.sigma_k_frac * g.h for m, g in zip(meta, grids)]
    for m, g, G_ in zip(meta, grids, Gk_st):      # launch-pulse reference over the SAME window as the box
        # expected fringe spacing along the ray: 2 pi / (power-weighted mean local wavenumber omega * n_phase)
        m["lam_fringe_expected"] = float(2.0 * np.pi * np.sum(amp ** 2) / np.sum(amp ** 2 * omega * G_ * m["n_loc"]))
        m["sig_launch"] = windowed_launch_rms(lam, amp, m["half_par"] / m["v_loc"])
        m["dur_pred_ratio"] = float(np.sqrt(m["sig_launch"] ** 2 + m["var_dt"]) / m["sig_launch"])
        m["h"] = g.h
    if verbose:
        tscale = fmt_time(1.0, setup.M_um)
        print(f"[{tag}] TIMELINE  (t* = carrier group time since launch, units M/c = {tscale}):  "
              + (f"enters r < {tl['r_window']:.1f} M at t* = {tl['t_entry']:.1f}" if tl["t_entry"] is not None else "")
              + f" | periapsis r = {tl['r_peri']:.2f} M at t* = {tl['t_peri']:.1f}"
              + (f" | leaves r < {tl['r_window']:.1f} M at t* = {tl['t_exit']:.1f}" if tl["t_exit"] is not None else "")
              + (f" | out-of-plane focal line at t* = {tl['t_focus']:.1f} (r = {tl['r_focus']:.1f} M)"
                 if tl["t_focus"] is not None else " | out-of-plane focal line not reached")
              + ((f" | {'device edge' if engine == 'optical' else 'flat-space boundary'} r = {tl['R_edge']:g} M: "
                  + (f"in at t* = {tl['t_edge_in']:.1f}" if tl["t_edge_in"] is not None else "never reached")
                  + (f", out at t* = {tl['t_edge_out']:.1f}" if tl["t_edge_out"] is not None else ""))
                 if tl.get("R_edge") is not None else "")
              + (f" | T_MAX = {cfg.t_max:g} ({fmt_time(cfg.t_max, setup.M_um)})" if late else " | T_MAX = None"))
        print(f"[{tag}] stations (r, t*): " + ", ".join(
            f"S{i + 1}{'*' if m['kind'] == 'late' else ''} {m['r']:.2f} M @ {m['t']:.1f}" for i, m in enumerate(meta))
            + " M" + ("   (* = after the lens region)" if any(m["kind"] == "late" for m in meta) else ""))
        print(f"[{tag}] spectrum: {n_lam} lines, {lam.min() * setup.nm_per_M:.0f}-{lam.max() * setup.nm_per_M:.0f} nm; "
              f"alias period {alias_period(lam):.2f} M (needed {P_req:.2f} M)")
        print(f"[{tag}] boxes (along x in-plane x out-of-plane): " + "; ".join(
            (f"{par_extent(m)[1] - par_extent(m)[0]:.1f}x{2 * hi:.1f}x{2 * ho:.1f} M" if m["kind"] != "late" else
             f"{g.hi[0] - g.lo[0]:.1f}x{g.hi[1] - g.lo[1]:.1f}x{g.hi[2] - g.lo[2]:.1f} M")
            + f" = {g.nvox / 1e6:.1f}e6 voxels"
            + (f" (h = {g.h:.4f})" if g.h != cfg.h else "") for m, g, (hi, ho) in zip(meta, grids, ext)))
        big = max(g.nvox for g in grids)
        if big > 4e7:
            print(f"[{tag}] NOTE: largest box {big / 1e6:.0f}e6 voxels -> ~{big * 28 / 1e9:.1f} GB peak memory")
        for i, (m, g) in enumerate(zip(meta, grids)):
            if g.h != cfg.h:
                print(f"[{tag}] S{i + 1}: station voxel h = {g.h:.4f} M ({setup.lam_lo / (G_max * m['n_loc']) / g.h:.1f} "
                      f"voxels per shortest local wavelength" + (")" if g.nvox < 0.97 * cfg.max_voxels else
                                                                 f"; set by --max-voxels {cfg.max_voxels:.2g})"))
            if m["trim"] < 1.0:
                cover = m["in_cover_sigma"]
                print(f"[{tag}] S{i + 1}: in-plane box margins reduced (x{m['trim']:.2f}): it holds the rays launched within "
                      f"{cover:.1f} sigma of the axis" + (f" (in-plane RMS ~{100 * _truncation_bias(cover):.1f} % low)"
                                                          if cover < cfg.n_sigma else ""))
            if m.get("over_budget"):
                print(f"[{tag}] NOTE S{i + 1}: box of {m['over_budget'] / 1e6:.0f}e6 voxels even at the coarsest voxel that "
                      f"still resolves the fringes ({cfg.min_vox_per_lambda:g} per shortest wavelength): expect "
                      f"~{m['over_budget'] * 28 / 1e9:.1f} GB of memory (a lens box is never cut)")
            if m["trim_par"] < 1.0:
                print(f"[{tag}] WARNING S{i + 1}: box still too large: shortened along the ray x{m['trim_par']:.2f} -- the "
                      f"dispersed tails are CLIPPED, the along-ray RMS is underestimated (raise --max-voxels)")
        # resolution check on the bluest colour that carries power (1 % quantile of the power spectrum): the extreme
        # blue tail (250 nm at 3 sigma) may sit below 3 voxels; its share is tiny and the kernel compensation covers it
        lam_p1 = float(lam[np.searchsorted(np.cumsum(amp ** 2) / np.sum(amp ** 2), 0.01)]) if lam[0] < lam[-1] else \
            float(lam[::-1][np.searchsorted(np.cumsum(amp[::-1] ** 2) / np.sum(amp ** 2), 0.01)])
        n_p1 = max(float(np.interp(lam_p1, lam[::-1], G_[::-1]) if lam[0] > lam[-1] else np.interp(lam_p1, lam, G_))
                   * m["n_loc"] for m, G_ in zip(meta, Gk_st))
        vox_p1 = lam_p1 / n_p1 / cfg.h
        print(f"[{tag}] kernel sigma_k = {cfg.sigma_k:.4g} M, voxel h = {cfg.h:.4g} M; shortest local wavelength "
              f"{setup.lam_lo / n_ph_max:.4f} M = {setup.lam_lo / n_ph_max / cfg.h:.1f} voxels "
              f"({lam_p1 * setup.nm_per_M:.0f} nm, the bluest 1 % of the power: {vox_p1:.1f} voxels)"
              + ("   (<3: increase resolution, i.e. lower --h)" if vox_p1 < 3 else ""))

    bundle = make_bundle(setup.b, setup.sigma_perp, setup.r_launch, cfg.n_sigma, cfg.coarse_spacing, engine, medium)
    ny, nz = bundle["shape"]
    if verbose:
        print(f"[{tag}] lattice {ny}x{nz} traced rays (spacing {cfg.coarse_spacing:.3f} M at launch); each station refines it "
              f"adaptively so that rays stay <= {cfg.fine_spacing:.3f} M apart there")
    _, _, r_exit = _radii(setup, cfg)
    kw = dict(ds_fine=cfg.ds_near, ds_mid=cfg.ds_mid, ds_far=cfg.ds_far, r_fine=_radii(setup, cfg)[1],
              r_exit=r_exit, record_centres=centres, record_radius=max(rec_R))
    if late:
        # one recording sphere per station (lens stations keep the common radius of the default run), and stop the
        # bundle once the last station has been crossed
        R_lens = max([R for R, m in zip(rec_R, meta) if m["kind"] != "late"], default=0.0)
        kw["record_radius"] = np.array([R_lens if m["kind"] != "late" else R for R, m in zip(rec_R, meta)])
        kw["r_exit"] = max(r_exit, max(float(np.linalg.norm(g.centre)) + R for g, R in zip(grids, rec_R)) + 1.0)
        kw["t_stop"] = _engine_time(max(m["t"] + 1.2 * R / m["v_loc"] for m, R in zip(meta, rec_R)) + 1.0,
                                    engine, medium, setup)
        if any(d != cfg.ds_near for d in ds_station):
            kw["ds_fine"] = np.array(ds_station)

    def trace(G=1.0, Gg=1.0):
        if engine == "gr":
            return trace_gr_bundle(bundle["X0"], bundle["D0"], spacetime=medium, **kw)
        return trace_optical_bundle(medium, bundle["X0"], bundle["D0"], G, Gg, **kw)

    t_tr = time.time()
    S, T, T_d, alive = trace()
    if device:
        T = (T, T_d)                     # tau and the dispersive optical length tau_d of every ray step
    del T_d
    captured = 1.0 - alive.mean()
    if verbose:
        print(f"[{tag}] traced the bundle: {S.shape[0]} recorded steps, {100 * captured:.1f}% captured "
              f"({time.time() - t_tr:.0f} s)")

    def station_flags(gi, m, sel):
        crossed, frac = caustic_status(bundle, S, sel, m["frame"][0]) if cfg.maslov else (False, 0.0)
        m["crossed_fraction"] = frac
        if np.isfinite(frac) and frac > 0.99:
            m["focal"] = "past"
        elif np.isfinite(frac) and frac > 0.01:
            m["focal"] = "inside"          # the focal line runs through the packet: ray optics not valid there
        elif crossed:
            m["focal"] = "edge"            # only the faint outer rays have crossed (Maslov phase applied to them)
        return crossed

    views = []
    n_thr = N_THREADS or min(8, os.cpu_count() or 1)
    if verbose:
        print(f"[{tag}] building the fields on {n_thr} thread{'s' if n_thr > 1 else ''}, deposition "
              + ("compiled (numba)" if _numba_scatter() is not None else
                 "numpy (pip install numba makes it ~3-4x faster)"))

    def finish_station(g, m, psi):
        """Moments and the picture data of one station; the 3-D field itself is then released."""
        m.update(moments(g, psi))
        views.append(station_view(g, psi))

    def station_report(gi, m, fe, fz, capped, t_st):
        if verbose:
            print(f"    station S{gi + 1} done ({time.time() - t_st:.0f} s, {m['n_samples'] / 1e6:.0f}e6 ray samples); "
                  f"ray map refined x{fe} (in-plane) x {fz} (out-of-plane)"
                  + ("  [CAPPED: residual ripple at the ray spacing]" if capped else "")
                  + ({"inside": f"  [FOCAL LINE inside the packet ({100 * m['crossed_fraction']:.0f}% of it past): "
                                f"ray optics invalid near it]",
                      "past": "  [past the out-of-plane focal line: Maslov phase -pi/2 applied]",
                      "edge": "  [outer rays past the focal line: Maslov phase applied to them]"}.get(m["focal"], "")))

    def build_station_device(gi, g, m, sel, sk, t_st):
        """One station's field with a device edge: phase from (tau, tau_d) through the two exact pulse tables."""
        G0, n_in = medium.G0, (m["n_loc"] if m["inside"] else medium.n_out)
        tau_c, tau_dc, t_s = m["tau_c"], m["tau_dc"], m["t"]
        # exact 1-D prediction along the central ray (slow variable = 0 there), from the PHYSICAL pulse
        rate = omega * Gk_st[gi]
        len_per_u = 1.0 / m["n_loc"]
        p_lo, p_hi = par_extent(m)
        u = np.arange(p_lo / len_per_u, p_hi / len_per_u, 0.05 / float(rate.max()))
        const = omega * (G0 * tau_c + (Gk - G0) * tau_dc - t_s)
        I1 = np.abs((amp * np.exp(1j * const)) @ np.exp(1j * np.outer(rate, u))) ** 2
        mu1 = np.sum(I1 * u) / np.sum(I1)
        m["rms_long_pred1d"] = float(np.sqrt(np.sum(I1 * (u - mu1) ** 2) / np.sum(I1)) * len_per_u)
        m["dur_1d_ratio"] = m["rms_long_pred1d"] / m["v_loc"] / m["sig_launch"]
        fe, fz, capped, gap = lattice_refinement(cfg, bundle, S, sel, cfg.ray_spacing_frac * sk,
                                                 2.5 if m["kind"] == "late" else None)
        m["refine"] = (fe, fz)
        crossed = station_flags(gi, m, sel)
        stride = max(1, int(sk / ds_station[gi] + 1e-9))
        dep = Depositor(g, sk)
        margin = _trim_margin(bundle, S, sel, g, gap) + (dep.m + 1) * g.h
        sel_dep = _trim_steps_to_box(S, g, sel, margin) if cfg.trim_steps else sel
        if cfg.kernel_comp:
            a_in = amp * kernel_gain(omega, Gk * n_in, sk)
            a_out = amp * kernel_gain(omega, np.full_like(Gk, G0 * medium.n_out), sk)
        else:
            a_in = a_out = amp
        weight_of = device_weights(medium, lam, a_in, a_out, Gk, tau_c, tau_dc, t_s, g, S, T,
                                   np.flatnonzero(sel_dep), margin + gap)
        sampler = StationSampler(cfg, bundle, S, T, sel_dep, g, (fe, fz), cfg.jacobian, crossed, stride)
        deposit_station(dep, sampler, weight_of, n_thr)
        m["n_samples"] = float(sum(len(c) for c in sampler.chunks()) * fe * fz * ny * nz)
        finish_station(g, m, dep.result())
        del dep, sampler, weight_of
        station_report(gi, m, fe, fz, capped, t_st)

    if not cfg.per_colour:
        for gi, (g, m) in enumerate(zip(grids, meta)):
            t_st = time.time()
            sel = _select_steps(S, g.centre, rec_R[gi])
            if not sel.any():
                finish_station(g, m, np.zeros(tuple(g.n), np.complex64))
                continue
            sk = cfg.sigma_k_frac * g.h                       # == cfg.sigma_k unless the late box was coarsened
            if device:
                build_station_device(gi, g, m, sel, sk, t_st)
                continue
            gains = kernel_gain(omega, Gk * m["n_loc"], sk) if cfg.kernel_comp else np.ones_like(omega)
            Tsel = T[sel]
            Tsel = Tsel[np.isfinite(Tsel)]
            table = pulse_table(lam, amp * gains, Gk, m["tau_c"], m["t"], Tsel.min() - m["tau_c"] - 1e-3,
                                Tsel.max() - m["tau_c"] + 1e-3)
            # exact 1-D prediction for the rms length along the ray, from the PHYSICAL pulse (the deposition kernel's
            # low-pass is exactly undone by `gains`, verified on straight rays to 5e-4)
            u_lo, du, Fphys = pulse_table(lam, amp, Gk, m["tau_c"], m["t"], *(table[0] + np.array([0.0, du_span(table)])))
            u = u_lo + du * np.arange(len(Fphys))
            len_per_u = m["v_loc"] if engine == "gr" else 1.0 / m["n_loc"]     # path length per unit of tau (T for GR)
            p_lo, p_hi = par_extent(m)
            x_u = u * len_per_u
            win = (x_u >= p_lo) & (x_u <= p_hi)
            I1 = np.abs(Fphys[win]) ** 2
            u1 = u[win]
            mu1 = np.sum(I1 * u1) / np.sum(I1)
            m["rms_long_pred1d"] = float(np.sqrt(np.sum(I1 * (u1 - mu1) ** 2) / np.sum(I1)) * len_per_u)
            m["dur_1d_ratio"] = m["rms_long_pred1d"] / m["v_loc"] / m["sig_launch"]
            fe, fz, capped, gap = lattice_refinement(cfg, bundle, S, sel, cfg.ray_spacing_frac * sk,
                                                     2.5 if m["kind"] == "late" else None)
            m["refine"] = (fe, fz)
            crossed = station_flags(gi, m, sel)
            stride = max(1, int(sk / ds_station[gi] + 1e-9))
            dep = Depositor(g, sk)
            sel_dep = _trim_steps_to_box(S, g, sel, _trim_margin(bundle, S, sel, g, gap) + (dep.m + 1) * g.h) \
                if cfg.trim_steps else sel
            sampler = StationSampler(cfg, bundle, S, T, sel_dep, g, (fe, fz), cfg.jacobian, crossed, stride)
            tau_c = m["tau_c"]
            deposit_station(dep, sampler, lambda tt, wt, table=table, tau_c=tau_c: wt * interp_table(table, tt - tau_c),
                            n_thr)
            m["n_samples"] = float(sum(len(c) for c in sampler.chunks()) * fe * fz * ny * nz)
            finish_station(g, m, dep.result())
            del dep, sampler
            if verbose:
                print(f"    station S{gi + 1} done ({time.time() - t_st:.0f} s, {m['n_samples'] / 1e6:.0f}e6 ray samples); "
                      f"ray map refined x{fe} (in-plane) x {fz} (out-of-plane)"
                      + ("  [CAPPED: residual ripple at the ray spacing]" if capped else "")
                      + ({"inside": f"  [FOCAL LINE inside the packet ({100 * m['crossed_fraction']:.0f}% of it past): "
                                    f"ray optics invalid near it]",
                          "past": "  [past the out-of-plane focal line: Maslov phase -pi/2 applied]",
                          "edge": "  [outer rays past the focal line: Maslov phase applied to them]"}.get(m["focal"], "")))
    else:
        deps = [Depositor(g, cfg.sigma_k_frac * g.h) for g in grids]
        crossed_st = {}
        T_dev = T if device else None                 # (tau, tau_d): one geometry for every colour
        for k, (l, a) in enumerate(zip(lam, amp)):
            if device:
                T = medium.G0 * T_dev[0] + (Gk[k] - medium.G0) * T_dev[1]      # phase time of colour k
            elif engine == "optical":
                S, T, _, alive = trace(float(Gk[k]), float(medium.Gg(l)))
            for gi, (g, m) in enumerate(zip(grids, meta)):
                sel = _select_steps(S, g.centre, rec_R[gi])
                if not sel.any():
                    continue
                sk = cfg.sigma_k_frac * g.h
                gain = float(kernel_gain(omega[k], Gk_st[gi][k] * m["n_loc"], sk)) if cfg.kernel_comp else 1.0
                fac = lattice_refinement(cfg, bundle, S, sel, cfg.ray_spacing_frac * sk)[:2]
                if gi not in crossed_st:
                    crossed_st[gi] = station_flags(gi, m, sel)
                sampler = StationSampler(cfg, bundle, S, T, sel, g, fac, cfg.jacobian, crossed_st[gi],
                                         max(1, int(sk / ds_station[gi] + 1e-9)))
                coef, om, t_m = a * gain, omega[k], m["t"]
                deposit_station(deps[gi], sampler,
                                lambda tt, wt, coef=coef, om=om, t_m=t_m: wt * coef * np.exp(1j * om * (tt - t_m)), n_thr)
            if verbose:
                print(f"    colour {k + 1}/{n_lam} lam = {l * setup.nm_per_M:.1f} nm deposited")
        for g, m, d in zip(grids, meta, deps):
            finish_station(g, m, d.result())
        del deps

    ref_long = meta[0]["rms"][0]
    ref_shear = meta[0]["rms"][1] / meta[0]["rms"][2] if meta[0]["rms"][2] else np.nan
    for m in meta:
        # coordinate-length ratio vs S1: mixes dephasing with the coordinate speed of light (GR: dr/dt = f)
        m["stretch"] = m["rms"][0] / ref_long if ref_long else np.nan
        # pulse DURATION relative to the Fourier-limited launch pulse: length / local group speed.  1 in GR
        # (vacuum is achromatic), >1 only through material dispersion.  m['dur_pred_ratio'] is the analytic value.
        m["duration_ratio"] = (m["rms"][0] / m["v_loc"]) / m["sig_launch"]
        # same, with the arrival-front tilt removed (see moments): the like-for-like comparison with the 1-D value
        m["duration_ratio_front"] = (m["rms_par_front"] / m["v_loc"]) / m["sig_launch"]
        # transverse aspect ratio (in-plane / out-of-plane) vs S1: lensing shear.  NOTE: for the analogue this is
        # NOT the GR shear (see differential_deflection)
        m["shear"] = (m["rms"][1] / m["rms"][2]) / ref_shear if ref_shear else np.nan
    if verbose:
        print(f"[{tag}] done in {time.time() - t_start:.0f} s")
    return dict(setup=setup, cfg=cfg, engine=engine, Xc=Xc, tg=tg_arr, grids=grids, views=views, meta=meta, lam=lam,
                amp=amp, captured=captured, n_lam=n_lam, alias=alias_period(lam), alias_needed=P_req, medium=medium,
                timeline=tl, r_edge=getattr(medium, "R", None), x_face=getattr(medium, "x_face", None))


def differential_deflection(setup, cfg, medium, db=0.3):
    """
    d(alpha)/d(b) of the analogue (profile fixed at b_inf = b) relative to GR (with the same GR_FLAT_OUTSIDE choice
    as the GR task), from two neighbouring rays per engine.  This is what controls packet shear/focusing.  Ratio = 1
    would be a faithful analogue.
    """
    space = Schwarzschild(cfg.r_edge if (cfg.gr_flat_outside and cfg.r_edge is not None) else None)

    def defl(engine, b):
        rho = _calibrate_offsets(np.array([b]), setup.r_launch, engine, space if engine == "gr" else medium)
        X0 = np.array([[-setup.r_launch, rho[0], 0.0]])
        D0 = np.array([[1.0, 0.0, 0.0]])
        kw = dict(ds_fine=cfg.ds_mid, ds_mid=cfg.ds_mid, ds_far=cfg.ds_far, r_fine=1e9, r_exit=setup.r_start,
                  record_centres=None)
        if engine == "gr":
            S = trace_gr_bundle(X0, D0, spacetime=space, **kw)[0][:, 0, :].astype(float)
        else:
            S = trace_optical_bundle(medium, X0, D0, 1.0, 1.0, record_radius=1e9, **kw)[0][:, 0, :].astype(float)
        d_in, d_out = S[4] - S[0], S[-1] - S[-5]
        return np.arctan2(d_in[1], d_in[0]) - np.arctan2(d_out[1], d_out[0])
    d_gr = (defl("gr", setup.b + db) - defl("gr", setup.b - db)) / (2 * db)
    d_op = (defl("optical", setup.b + db) - defl("optical", setup.b - db)) / (2 * db)
    return float(d_op / d_gr), float(d_gr)


def figures(res, tag, title, outdir="."):
    grids, views, meta, setup, cfg = res["grids"], res["views"], res["meta"], res["setup"], res["cfg"]
    n = len(grids)
    subtitle = (f"\u03bb0 = {setup.lam0_nm:g} nm, \u03c3\u03bb = {setup.lam_sigma_nm:g} nm "
                f"({setup.lam_lo * setup.nm_per_M:.0f}\u2013{setup.lam_hi * setup.nm_per_M:.0f} nm)   \u00b7   packet width "
                f"{fmt_len(setup.packet_width_um)}   \u00b7   1 M/c = {fmt_time(1.0, setup.M_um)}   \u00b7   "
                + ("T_MAX = None (lens region)" if cfg.t_max is None else
                   f"T_MAX = {cfg.t_max:g} M ({fmt_time(cfg.t_max, setup.M_um)})")
                + ((f"   \u00b7   device edge R = {res['r_edge']:g} M (uniform, non-dispersive outside)"
                    if res["engine"] == "optical" else f"   \u00b7   flat spacetime for r > {res['r_edge']:g} M")
                   if res.get("r_edge") is not None else "")
                + (f"   \u00b7   packet created at r = {res['spawn_r']:g} M" if res.get("spawn_r") is not None else "")
                + f"   \u00b7   voxel {cfg.h:g} M   \u00b7   amplitude "
                + ("1/\u221aJ" if cfg.jacobian else "legacy 1/J"))

    # ---------------- per-station figure ----------------
    row_h, top_in, bot_in = 4.75, 2.35, 0.35
    H = n * row_h + top_in + bot_in
    fig = plt.figure(figsize=(21.5, H))
    fig.patch.set_facecolor(BG)
    gs = GridSpec(n, 4, figure=fig, width_ratios=[1.12, 1.6, 1.02, 0.66], hspace=0.52, wspace=0.30,
                  left=0.035, right=0.985, top=1.0 - top_in / H, bottom=bot_in / H)
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for i in range(n):
        info = dict(meta[i], h_ref=cfg.h)
        station_panel(fig, [gs[i, j] for j in range(4)], views[i], info)
        head, sub = _station_header(meta[i], i, setup, cfg, n)
        y_top = gs[i, 1].get_position(fig).y1
        th = fig.text(0.012, y_top + 0.24 / H, head, color=ACCENT, fontsize=FS["row"], fontweight="bold",
                      ha="left", va="bottom")
        x_sub = to_fig.transform((th.get_window_extent(renderer=renderer).x1, 0))[0]
        fig.text(x_sub + 0.015, y_top + 0.24 / H, sub, color=FG, fontsize=FS["row"] - 1.5, ha="left", va="bottom")
        if i < n - 1:
            ysep = gs[i + 1, 1].get_position(fig).y1 + 0.78 / H
            fig.add_artist(plt.Line2D([0.01, 0.99], [ysep, ysep], color=_ink(0.12), lw=1.0,
                                      transform=fig.transFigure))
    heads = ["packet in 3-D  (|\u03c8| = 35 %, 65 %)", "Re \u03c8 in the orbital plane  (" + ("lines" if WHITE_BACKGROUND else "gold")
             + ": |\u03c8| = 35 %, 65 %)",
             "cross-section |\u03c8| at the peak", "numbers"]
    y_head = gs[0, 1].get_position(fig).y1 + 0.80 / H
    for j, t in enumerate(heads):
        pos = gs[0, j].get_position(fig)
        fig.text(0.5 * (pos.x0 + pos.x1), y_head, t, color=FG, fontsize=FS["colhead"], fontweight="bold",
                 ha="center", va="bottom")
    fig.text(0.5, 1.0 - 0.18 / H, title, color=FG, fontsize=FS["suptitle"], fontweight="bold", ha="center",
             va="top")
    fig.text(0.5, 1.0 - 0.72 / H, subtitle, color=FG2, fontsize=FS["subtitle"], ha="center", va="top")
    paper = cfg.t_max is None
    p1 = f"{outdir}/{tag}_stations{'_detail' if paper else ''}.png"
    fig.savefig(p1, dpi=110, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    out = [p1]
    if paper:            # T_MAX = None: the main station figure is the one for the paper (PNG + PDF)
        out = station_figure_paper(res, [f"{outdir}/{tag}_stations.png", f"{outdir}/{tag}_stations.pdf"]) + out

    # ---------------- overview ----------------
    fig2 = overview(res, title, subtitle, blowup=cfg.blowup)
    p2 = f"{outdir}/{tag}_overview.png"
    fig2.savefig(p2, dpi=110, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig2)

    rec = [{k: v for k, v in m.items() if k not in ("centre", "frame")} for m in meta]
    p3 = f"{outdir}/{tag}_diagnostics.json"
    extra = {}
    if res["engine"] == "optical":
        extra = dict(cauchy_A=cfg.cauchy_A, cauchy_B_nm2=cfg.cauchy_B,
                     index_normalisation=("P0=%g" % cfg.norm_p0) if cfg.norm_p0 else "infinity",
                     differential_deflection_ratio=res.get("ddefl_ratio"))
    with open(p3, "w") as f:
        json.dump(dict(engine=res["engine"], captured=res["captured"], setup=res["setup_report"],
                       n_lam=res["n_lam"], alias_period_M=res["alias"], alias_needed_M=res["alias_needed"],
                       h=cfg.h, kernel_comp=cfg.kernel_comp, jacobian_amplitude=cfg.jacobian, t_max_M=cfg.t_max,
                       r_edge_setting_M=cfg.r_edge, gr_flat_outside=bool(cfg.gr_flat_outside), r_edge_M=res.get("r_edge"),
                       normalization=bool(cfg.normalization), packet_created_at_r_M=res.get("spawn_r"),
                       start_radius_M=setup.r_start,
                       timeline_M=res.get("timeline"), **extra, stations=rec), f, indent=2, default=_json_default)
    return out + [p2, p3]


def _json_default(o):
    if isinstance(o, (np.ndarray, tuple)):
        return list(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return float(o)


def print_table(res):
    print("  duration/launch = rms pulse duration relative to the undispersed launch pulse "
          "(same window for all three; meas = 3-D reconstruction; 1-D = exact sum of the spectrum; Gauss = quadrature estimate)")
    print("  (tilt-corr = meas with the arrival-front tilt removed; in GR the tilt is a coordinate effect, see moments)")
    print("  sizes: sigma_L = rms length along the ray, sigma_W = width in the orbital plane, sigma_H = height out of it")
    print("  station    r/M     t*/M   sigma_L   sigma_W   sigma_H    duration/launch: meas  tilt-corr   1-D   Gauss  "
          "sigma_W/sigma_H vs S1")
    for i, m in enumerate(res["meta"]):
        flag = {"inside": "  focal line inside", "past": "  past focal line",
                "edge": "  outer rays past focal line"}.get(m.get("focal"), "")
        flag += "  (late)" if m.get("kind") == "late" else ""
        flag += f"  CLIPPED x{m['trim_par']:.2f}" if m.get("trim_par", 1.0) < 1.0 else ""
        print(f"  S{i + 1:<3d}    {m['r']:6.2f}  {m['t']:7.2f}   {m['rms'][0]:8.4f}  {m['rms'][1]:8.4f}  {m['rms'][2]:8.4f}"
              f"                    {m['duration_ratio']:7.3f}  {m['duration_ratio_front']:7.3f}  "
              f"{m.get('dur_1d_ratio', float('nan')):6.3f} "
              f"{m['dur_pred_ratio']:6.3f}      {m['shear']:6.3f}{flag}")


# =====================================================================
#  PART 5 -- command line
# =====================================================================
def make_setup(engine, a, spawn_r=None):
    t = dict(TASKS[engine])
    if a.b_over_rs is not None:
        t["b_over_rs"] = a.b_over_rs
    if a.start_over_rs is not None:
        t["start_over_rs"] = a.start_over_rs
    if spawn_r is not None:                     # NORMALIZATION = False: the packet is created at r = R_EDGE
        t["start_over_rs"] = spawn_r / 2.0
    if engine == "optical":
        M_um = a.opt_bh_um if a.opt_bh_um is not None else t["M_um"]
        sim = M_um
        sig = a.lam_sigma_opt if a.lam_sigma_opt is not None else t["lam_sigma_nm"]
    else:
        M_um = a.gr_bh_um if a.gr_bh_um is not None else t["M_um"]
        sim = a.gr_sim_um if a.gr_sim_um is not None else (
            a.opt_bh_um if a.opt_bh_um is not None else TASKS["optical"]["M_um"])
        sig = a.lam_sigma_gr if a.lam_sigma_gr is not None else t["lam_sigma_nm"]
    return Setup(engine, M_um, sim, t["b_over_rs"], t["start_over_rs"], a.packet_width, a.lam0_nm, sig,
                 a.range_sigma)


def main():
    global N_THREADS, USE_NUMBA
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "coherent_wavepacket_3d"))
    p.add_argument("--only", choices=["gr", "optical", "both"], default="both")
    p.add_argument("--quick", action="store_true", help="coarse, fast preview")
    p.add_argument("--t-max", type=lambda x: None if x.strip().lower() == "none" else float(x), default=T_MAX,
                   help="follow the packet up to t* = T_MAX [M/c] (default: the T_MAX set at the top of the file, "
                        f"now {T_MAX}; None = lens region only)")
    p.add_argument("--late-stations", type=int, default=N_STATIONS_LATE,
                   help="stations added between the lens region and T_MAX (default %(default)s)")
    p.add_argument("--max-voxels", type=float, default=Config.max_voxels,
                   help="voxel budget of one late-station box (default %(default).2g)")
    p.add_argument("--late-vox", type=float, default=Config.late_vox_per_lambda,
                   help="late-station voxel = shortest local wavelength / this (default %(default)g; 0 = use --h)")
    p.add_argument("--b-over-rs", type=float, default=None, help="impact parameter / R_S for BOTH tasks "
                   f"(defaults: optical {TASKS['optical']['b_over_rs']:g}, GR {TASKS['gr']['b_over_rs']:g})")
    p.add_argument("--start-over-rs", type=float, default=None, help="start radius / R_S for BOTH tasks "
                   f"(defaults: optical {TASKS['optical']['start_over_rs']:g}, GR {TASKS['gr']['start_over_rs']:g})")
    p.add_argument("--opt-bh-um", type=float, default=None, help="M of the optical device [um] (default 2.5)")
    p.add_argument("--gr-bh-um", type=float, default=None, help="physical M of the real hole [um] (default 1.5e9)")
    p.add_argument("--gr-sim-um", type=float, default=None,
                   help="M [um] at which the GR wave field is resolved (default: the optical device's M)")
    p.add_argument("--packet-width", type=float, default=PACKET_WIDTH_UM, help="rms packet width [um]")
    p.add_argument("--lam0-nm", type=float, default=LAMBDA_CENTER_NM)
    p.add_argument("--lam-sigma-opt", type=float, default=None, help=f"rms of the POWER spectrum [nm] (default {TASKS['optical']['lam_sigma_nm']:g})")
    p.add_argument("--lam-sigma-gr", type=float, default=None, help=f"same for the GR task (default {TASKS['gr']['lam_sigma_nm']:g})")
    p.add_argument("--range-sigma", type=float, default=LAMBDA_RANGE_SIGMA)
    p.add_argument("--A", type=float, default=CAUCHY_A)
    p.add_argument("--B", type=float, default=CAUCHY_B_NM2, help="Cauchy B [nm^2]")
    p.add_argument("--r-edge", type=lambda x: None if x.strip().lower() == "none" else float(x), default=R_EDGE,
                   help="edge of the optical black hole [M]: uniform non-dispersive medium outside (default: R_EDGE at "
                        f"the top of the file, now {R_EDGE}; none = previous model)")
    p.add_argument("--gr-flat-outside", action=argparse.BooleanOptionalAction, default=GR_FLAT_OUTSIDE,
                   help="GR: flat spacetime for r > R_EDGE (default: GR_FLAT_OUTSIDE at the top of the file, now "
                        f"{GR_FLAT_OUTSIDE})")
    p.add_argument("--normalization", action=argparse.BooleanOptionalAction, default=NORMALIZATION,
                   help="edge model (default: NORMALIZATION at the top of the file, now "
                        f"{NORMALIZATION}); --no-normalization creates the packet at r = R_EDGE instead, in both tasks")
    p.add_argument("--norm", choices=["P0", "inf"], default="P0",
                   help="index normalisation: n_eff(P0)=1 (repository code, default) or n_eff(infinity)=1 (paper text)")
    p.add_argument("--p0", type=float, default=P0_NORM)
    p.add_argument("--n-lam", type=int, default=0, help="spectral lines (0 = automatic)")
    p.add_argument("--n-lam-min", type=int, default=Config.n_lam_min)
    p.add_argument("--h", type=float, default=Config.h,
                   help="voxel size [M] (default: lambda0 / %g, i.e. 0.025 M for the 2.5 um device)" % VOXELS_PER_LAMBDA0)
    p.add_argument("--stations", type=int, default=Config.n_stations)
    p.add_argument("--n-sigma", type=float, default=Config.n_sigma)
    p.add_argument("--refine", type=int, default=Config.refine, help="coarse/fine lattice spacing ratio at launch")
    p.add_argument("--blowup", type=float, default=Config.blowup)
    p.add_argument("--legacy-amplitude", action="store_true",
                   help="sum the rays with the previous version's weights (amplitude ~ 1/J) instead of the geometric-"
                        "optics amplitude 1/sqrt(J) (default since this revision)")
    p.add_argument("--jacobian-amplitude", action="store_true", help=argparse.SUPPRESS)   # now the default
    p.add_argument("--per-colour", action="store_true", help="colour-by-colour loop (verification, slow)")
    p.add_argument("--no-kernel-comp", action="store_true")
    p.add_argument("--threads", type=int, default=N_THREADS,
                   help="threads used to build the fields (default: one per core, at most 8)")
    p.add_argument("--no-numba", action="store_true", help="do not use numba even if it is installed")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # NORMALIZATION = False: no edge model; the packet is created at r = R_EDGE in both tasks
    spawn_r = a.r_edge if (not a.normalization and a.r_edge is not None) else None
    N_THREADS = max(0, a.threads)
    USE_NUMBA = not a.no_numba

    num = dict(h=a.h, n_stations=a.stations, n_sigma=a.n_sigma, refine=a.refine, n_lam=a.n_lam,
               n_lam_min=a.n_lam_min, blowup=a.blowup, jacobian=not a.legacy_amplitude, per_colour=a.per_colour,
               kernel_comp=not a.no_kernel_comp, cauchy_A=a.A, cauchy_B=a.B,
               norm_p0=(a.p0 if a.norm == "P0" else None), t_max=a.t_max, n_late=a.late_stations,
               r_edge=(None if spawn_r is not None else a.r_edge),
               gr_flat_outside=(a.gr_flat_outside and spawn_r is None), normalization=a.normalization,
               max_voxels=a.max_voxels, late_vox_per_lambda=a.late_vox)
    if a.quick:
        num.update(h=(max(a.h, 0.05) if a.h is not None else None), refine=min(a.refine, 2),
                   n_lam_min=min(a.n_lam_min, 24))
    cfg = Config(**num)

    written = []
    tasks = [t for t in ("gr", "optical") if a.only in (t, "both")]
    results = {}
    for task in tasks:
        setup = make_setup(task, a, spawn_r)
        print(f"\n=== {'TASK 1: general relativity (exact Schwarzschild geodesics)' if task == 'gr' else 'TASK 2: optical analogue (finite-n profile, continuous ray tracing)'} ===")
        srep = setup.report()
        if spawn_r is not None:
            print(f"[{task.upper()}] NORMALIZATION = False: no edge / outer region; the packet is CREATED at r = "
                  f"{spawn_r:g} M (launch plane x = -{setup.r_launch:.2f} M), collimated and undispersed, inside the "
                  + ("full analogue medium" if task == "optical" else "Schwarzschild spacetime"))
        cfg_t = copy.copy(cfg)                    # per task: the automatic voxel / blow-up follow its scale
        if cfg_t.h is None:
            cfg_t.h = float(setup.lam0 / VOXELS_PER_LAMBDA0) * (2.0 if a.quick else 1.0)
        if cfg_t.blowup is None:
            cfg_t.blowup = float(BLOWUP_REF * 0.6 / setup.sigma_perp)
        if abs(cfg_t.h - 0.025) > 1e-9:
            print(f"[{task.upper()}] voxel h = {cfg_t.h:.4g} M (= lambda0 / {setup.lam0 / cfg_t.h:.3g}; scales with the "
                  f"wavelength in units of M, i.e. with 1 / M_sim: {fmt_len(setup.sim_M_um)} here)")
        res = run(setup, cfg_t, task)
        res["setup_report"] = srep
        res["spawn_r"] = spawn_r
        if task == "optical":
            ratio, d_gr = differential_deflection(setup, cfg_t, res["medium"])
            res["ddefl_ratio"] = ratio
            print(f"[OPTICAL] differential deflection d(alpha)/db at b = {setup.b:g} M:  analogue / GR = {ratio:.2f}  "
                  f"(GR: {d_gr:+.4f} rad/M).  The profile is exact only for b = b_inf; neighbouring rays are bent "
                  f"{ratio:.1f}x too differentially, so the in-plane/out-of-plane SIZES below (focusing, shear) are "
                  f"not the GR ones.  Trajectory of the central ray and the dispersion are unaffected.")
        print_table(res)
        title = ("General relativity \u2014 exact Schwarzschild null-geodesic bundle:  "
                 f"b = {setup.b_over_rs:g} R_S,  M = {fmt_len(setup.M_um)}"
                 if task == "gr" else
                 f"Optical analogue (finite-n, Eq. 40):  b = {setup.b_over_rs:g} R_S,  M = {fmt_len(setup.M_um)},  "
                 f"A = {cfg.cauchy_A:g},  B = {cfg.cauchy_B:.0f} nm\u00b2")
        written += figures(res, "gr" if task == "gr" else "opt", title, a.out)
        results[task] = res
    print("\nWritten:")
    for f in written:
        print(" ", f)


if __name__ == "__main__":
    main()