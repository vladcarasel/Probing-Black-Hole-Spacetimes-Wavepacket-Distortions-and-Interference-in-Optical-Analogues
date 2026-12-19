"""Is the light reaching the square below the black hole converged in the grid?

The two crossing waves in the square of reEz_wavelength_sweep.py carry about
1% of the incident intensity. Weak scattered light of this kind can be
sensitive to the grid: the circular annulus edges, the absorbing core and the
absorbing channel are staircased on the square grid, and the phase velocity
carries a small numerical error. This script repeats the single-beam case of
profile_smoothness_test.py at several resolutions (grid points per
wavelength), for the 21-annulus profile and for the continuous profile, and
reports the same quantities in the square.

The PML is either a fixed number of cells (--pml-cells, as in the paper's
standard runs, which makes it thinner as the grid is refined) or, by default,
a fixed physical thickness of PML_THICKNESS wavelengths, so that only the grid
changes between runs.

Usage:
    python resolution_convergence_test.py --solve                # lambda = 0.6 um
    python resolution_convergence_test.py --wavelength 1 --pml-cells 12 \\
        --resolutions 10 12.5 15 20                               # first test
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

# Imported first: it puts General/ and the ray-tracing code on sys.path.
from profile_smoothness_test import (
    SMOOTH_SIGMA, _incident_intensity, _mask, _set_profile, two_wave_fraction,
)
from cases import kn_auto_P_min
from fdfd import FDFD2D
from plots_fdfd import M, P0
from reEz_wavelength_sweep import B_INF, MIN_DOMAIN, A, RHO_Q, SQUARE


PROFILES = ("21", "continuous")
PML_THICKNESS = 1.2       # in wavelengths: 12 cells at the standard lambda/10
OUTPUT_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "fdfd_resolution_test"))


def _pml_tag(pml_cells):
    return f"pml{pml_cells}cells" if pml_cells else f"pml{PML_THICKNESS:g}lambda"


def _run_path(profile, wavelength, resolution, pml_cells):
    return os.path.join(
        OUTPUT_DIR, f"run_{profile}_lambda_{wavelength:g}_res_{resolution:g}_"
                    f"{_pml_tag(pml_cells)}.npz")


def solve_all(wavelength, resolutions, pml_cells):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    p_min = kn_auto_P_min(A, RHO_Q, B_INF)
    domain = max(60 * wavelength, MIN_DOMAIN)
    for resolution in resolutions:
        n_pml = pml_cells or int(round(PML_THICKNESS * resolution))
        for profile in PROFILES:
            path = _run_path(profile, wavelength, resolution, pml_cells)
            if os.path.exists(path):
                continue
            fdfd = FDFD2D(domain, domain, wavelength / resolution, wavelength,
                          n_pml)
            print(f"profile {profile}, lambda = {wavelength:g} um, "
                  f"{resolution:g} points per wavelength, {n_pml} PML cells, "
                  f"grid {fdfd.Nx} x {fdfd.Ny}", flush=True)
            _set_profile(fdfd, profile, p_min)
            fdfd.set_gaussian_beam_source(B_INF * M, wavelength / 2, P0 * M)
            fdfd.solve()
            # Keep a crop around the square and the channel reference line.
            sx = (fdfd.x >= -9.0) & (fdfd.x <= 16.0)
            sy = (fdfd.y >= -21.0) & (fdfd.y <= -1.0)
            np.savez_compressed(
                path, x=fdfd.x[sx], y=fdfd.y[sy],
                E_z=fdfd.E_z[np.ix_(sx, sy)].astype(np.complex64),
            )


def analyse(wavelength, resolutions, pml_cells):
    print(f"lambda = {wavelength:g} um, PML {_pml_tag(pml_cells)}")
    print(f"{'res':>5} {'profile':>10} {'I_sq/I_inc':>11} {'V':>6} "
          f"{'two-wave':>9}")
    for resolution in resolutions:
        for profile in PROFILES:
            d = np.load(_run_path(profile, wavelength, resolution, pml_cells))
            x, y = d["x"], d["y"]
            E = d["E_z"].astype(complex)
            I = np.abs(E) ** 2 / _incident_intensity(x, y, E)
            sq = _mask(x, y, SQUARE)
            local_mean = gaussian_filter(I, SMOOTH_SIGMA * wavelength
                                         / (x[1] - x[0]))
            V = np.std(I[sq] / local_mean[sq] - 1)
            frac = two_wave_fraction(x, y, E, wavelength)
            print(f"{resolution:5g} {profile:>10} {I[sq].mean():11.2e} "
                  f"{V:6.3f} {frac:9.2f}", flush=True)
    tag = f"lambda_{wavelength:g}um_{_pml_tag(pml_cells)}"
    plot_square(PROFILES, wavelength, resolutions, pml_cells,
                f"square_vs_resolution_{tag}.png")


def plot_square(profiles, wavelength, resolutions, pml_cells, filename):
    # Re(E_z) in the square, in units of the incident amplitude, on a common
    # colour scale for every panel.
    x0, x1, y0, y1 = SQUARE
    fig, axes = plt.subplots(len(profiles), len(resolutions),
                             figsize=(4.2 * len(resolutions),
                                      4.0 * len(profiles)),
                             facecolor="white", squeeze=False)
    for row, profile in enumerate(profiles):
        for col, resolution in enumerate(resolutions):
            d = np.load(_run_path(profile, wavelength, resolution, pml_cells))
            x, y = d["x"], d["y"]
            E = d["E_z"].astype(complex)
            E = E / np.sqrt(_incident_intensity(x, y, E))
            sx = (x >= x0) & (x <= x1)
            sy = (y >= y0) & (y <= y1)
            ax = axes[row, col]
            im = ax.pcolormesh(x[sx], y[sy], E.real[np.ix_(sx, sy)].T,
                               cmap="RdBu_r", vmin=-0.15, vmax=0.15,
                               shading="gouraud", rasterized=True)
            label = ("continuous $n(P)$" if profile == "continuous"
                     else rf"$N_\mathrm{{ann}}={profile}$")
            ax.set_title(rf"{label}, $\lambda/\Delta x={resolution:g}$",
                         fontsize=12)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02,
                 label=r"$\mathrm{Re}(E_z)/\sqrt{I_\mathrm{inc}}$")
    out = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve", action="store_true",
                        help="run the missing simulations before analysing")
    parser.add_argument("--wavelength", type=float, default=0.6,
                        help="wavelength in um (default: %(default)s)")
    parser.add_argument("--resolutions", type=float, nargs="+",
                        default=(10, 15, 20, 25),
                        help="grid points per wavelength (default: %(default)s)")
    parser.add_argument("--pml-cells", type=int, default=None,
                        help="fixed number of PML cells (default: fixed "
                             f"thickness of {PML_THICKNESS:g} wavelengths)")
    args = parser.parse_args()
    if args.solve:
        solve_all(args.wavelength, args.resolutions, args.pml_cells)
    analyse(args.wavelength, args.resolutions, args.pml_cells)


if __name__ == "__main__":
    main()
