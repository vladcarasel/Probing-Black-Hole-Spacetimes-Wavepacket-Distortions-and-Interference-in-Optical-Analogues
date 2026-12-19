"""Does the checkerboard below the black hole come from the annulus interfaces?

The two waves crossing in the square of reEz_wavelength_sweep.py are weak and
travel away from the black hole (down-left and down-right), which suggests
light reflected by the steps of the piecewise-constant index. FDFD does not
need annuli: the permittivity can be set cell by cell from the continuous
profile n(P). If the checkerboard is caused by the interfaces, it must weaken
as the steps get smaller (more annuli) and disappear for the continuous
profile.

Setup, identical for every run except the index profile:
* extremal Reissner-Nordstrom case (a = 0, rho_Q = 1, b_inf = 5.4);
* the grid, beam, absorbing channel and absorbing core of
  reEz_wavelength_sweep.py;
* profiles: N_ann = 21 (the one used in the paper), 42, 84 annuli, and the
  continuous profile eps = n(R/M)^2 for R_min < R <= R0.

Analysis, in the square of reEz_wavelength_sweep.py:
* mean intensity, relative to the incident beam on the channel centreline;
* fringe visibility, rms of |E_z|^2 / <|E_z|^2>_local - 1 (as in
  coherence_test.py);
* two-wave fraction: share of sample points where the windowed FFT of
  interfringe_blobs.py finds both waves, the weaker one carrying at least
  MIN_POWER_RATIO of the power of the stronger.

Note on directions: the solver uses the exp(+i omega t) convention (absorbers
have Im(eps) < 0), so a wave travels along -k, where k is the FFT peak.

Usage:
    python profile_smoothness_test.py --solve   # run the simulations
    python profile_smoothness_test.py           # analyse saved runs and plot
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_CODE_DIR, "..", ".."))
for _path in (
    _CODE_DIR,
    os.path.join(_REPO_ROOT, "General"),
    os.path.join(_REPO_ROOT, "RayTracing", "code"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cases import kn_auto_P_min
from fdfd import FDFD2D
from interfringe_blobs import (
    MIN_CROSSING_ANGLE, MIN_POWER_RATIO, SECTOR_A, SECTOR_B, WINDOW,
    _sector_peak,
)
from Kerr_Newman import refractive_index_kn_continuous
from plots_fdfd import M, N_PML, P0, RESOLUTION
from ray_tracing_snell import build_kn_annuli
from reEz_wavelength_sweep import A, B_INF, ELL_SIGN, MIN_DOMAIN, RHO_Q, SQUARE


WAVELENGTHS = (0.6, 1.0)
PROFILES = ("21", "42", "84", "continuous")
SMOOTH_SIGMA = 1.0        # local-mean blur, in wavelengths
SAMPLE_STEP = 0.5         # two-wave sampling step, in wavelengths
# Incident-beam reference: channel centreline, below the entry into the lens.
CHANNEL_LINE = (B_INF * M, -20.0, -14.0)
OUTPUT_DIR = os.path.abspath(
    os.path.join(_CODE_DIR, "..", "results", "fdfd_profile_test")
)


def _run_path(profile, wavelength):
    return os.path.join(OUTPUT_DIR, f"run_{profile}_lambda_{wavelength:g}um.npz")


def _set_profile(fdfd, profile, p_min):
    if profile == "continuous":
        XX, YY = np.meshgrid(fdfd.x, fdfd.y, indexing="ij")
        P = np.hypot(XX, YY) / M
        inside = (P > p_min) & (P <= P0)
        n = refractive_index_kn_continuous(
            P[inside], A, RHO_Q, B_INF, ELL_SIGN, P0
        )
        n_min = refractive_index_kn_continuous(
            np.array([p_min]), A, RHO_Q, B_INF, ELL_SIGN, P0
        )[0]
        eps = np.ones_like(P, dtype=complex)
        eps[inside] = n ** 2
        eps[P <= p_min] = n_min ** 2 - 1j * np.pi
        fdfd.eps_r = eps
    else:
        edges, n_values = build_kn_annuli(
            A, RHO_Q, B_INF, ELL_SIGN, p_min, P0, int(profile)
        )
        fdfd.set_annular_permittivity(
            0.0, 0.0, edges * M, n_values, n_values[-1] ** 2 - 1j * np.pi,
        )


def solve_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    p_min = kn_auto_P_min(A, RHO_Q, B_INF)
    for wavelength in WAVELENGTHS:
        for profile in PROFILES:
            if os.path.exists(_run_path(profile, wavelength)):
                continue
            print(f"profile {profile}, lambda = {wavelength:g} um", flush=True)
            domain = max(60 * wavelength, MIN_DOMAIN)
            fdfd = FDFD2D(domain, domain, wavelength / RESOLUTION, wavelength,
                          N_PML)
            _set_profile(fdfd, profile, p_min)
            # The beam source also writes the absorbing channel into eps_r.
            fdfd.set_gaussian_beam_source(B_INF * M, wavelength / 2, P0 * M)
            fdfd.solve()
            np.savez_compressed(
                _run_path(profile, wavelength), x=fdfd.x, y=fdfd.y,
                E_z=fdfd.E_z.astype(np.complex64), wavelength=wavelength,
            )


def _mask(x, y, region):
    x0, x1, y0, y1 = region
    return ((x[:, None] >= x0) & (x[:, None] <= x1)
            & (y[None, :] >= y0) & (y[None, :] <= y1))


def _incident_intensity(x, y, E):
    ix = np.argmin(np.abs(x - CHANNEL_LINE[0]))
    line = (y >= CHANNEL_LINE[1]) & (y <= CHANNEL_LINE[2])
    return (np.abs(E[ix, line]) ** 2).mean()


def two_wave_fraction(x, y, E, wavelength, n_fft=256):
    dx = x[1] - x[0]
    k0 = 2 * np.pi / wavelength
    half = int(round(WINDOW * wavelength / dx / 2))
    u = np.arange(-half, half + 1)
    taper = np.exp(-(u[:, None] ** 2 + u[None, :] ** 2) / (2 * (half / 2) ** 2))
    k = np.fft.fftfreq(n_fft, dx) * 2 * np.pi
    KX, KY = np.meshgrid(k, k, indexing="ij")
    x0, x1, y0, y1 = SQUARE
    step = SAMPLE_STEP * wavelength
    hits, total = 0, 0
    for xc in np.arange(x0, x1 + 1e-9, step):
        for yc in np.arange(y0, y1 + 1e-9, step):
            i = np.argmin(np.abs(x - xc))
            j = np.argmin(np.abs(y - yc))
            patch = E[i - half:i + half + 1, j - half:j + half + 1]
            P = np.abs(np.fft.fft2(patch * taper, s=(n_fft, n_fft))) ** 2
            kA, pA = _sector_peak(P, KX, KY, k0, SECTOR_A)
            kB, pB = _sector_peak(P, KX, KY, k0, SECTOR_B)
            total += 1
            if kA is None or kB is None:
                continue
            if min(pA, pB) < MIN_POWER_RATIO * max(pA, pB):
                continue
            cos_t = kA @ kB / np.linalg.norm(kA) / np.linalg.norm(kB)
            if np.degrees(np.arccos(cos_t)) >= MIN_CROSSING_ANGLE:
                hits += 1
    return hits / total


def analyse():
    results = {}
    print(f"{'lambda':>6} {'profile':>10} {'I_sq/I_inc':>11} "
          f"{'V':>6} {'two-wave':>9}")
    for wavelength in WAVELENGTHS:
        for profile in PROFILES:
            d = np.load(_run_path(profile, wavelength))
            x, y = d["x"], d["y"]
            E = d["E_z"].astype(complex)
            I = np.abs(E) ** 2 / _incident_intensity(x, y, E)
            sq = _mask(x, y, SQUARE)
            local_mean = gaussian_filter(I, SMOOTH_SIGMA * wavelength
                                         / (x[1] - x[0]))
            row = (I[sq].mean(), np.std(I[sq] / local_mean[sq] - 1),
                   two_wave_fraction(x, y, E, wavelength))
            results[profile, wavelength] = (x, y, E, I) + row
            print(f"{wavelength:6g} {profile:>10} {row[0]:11.2e} "
                  f"{row[1]:6.3f} {row[2]:9.2f}")
    _plot(results)


def _plot(results):
    for wavelength in WAVELENGTHS:
        fig, axes = plt.subplots(2, len(PROFILES),
                                 figsize=(5.0 * len(PROFILES), 9.5),
                                 facecolor="white")
        x0, x1, y0, y1 = SQUARE
        I_max = max(np.percentile(r[3][_mask(r[0], r[1], SQUARE)], 99)
                    for (p, lam), r in results.items() if lam == wavelength)
        for col, profile in enumerate(PROFILES):
            x, y, E, I, I_sq, V, frac = results[profile, wavelength]
            label = ("continuous $n(P)$" if profile == "continuous"
                     else rf"$N_\mathrm{{ann}}={profile}$")
            ax = axes[0, col]
            re = E.real / np.abs(E).max()
            ax.pcolormesh(x, y, re.T, cmap="RdBu_r", vmin=-0.15, vmax=0.15,
                          shading="gouraud", rasterized=True)
            ax.add_patch(plt.Circle((0, 0), P0 * M, fill=False, color="0.3"))
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                       color="k", ls="--", lw=1.5))
            ax.set_title(rf"{label}: $\mathrm{{Re}}(E_z)/\max|E_z|$",
                         fontsize=11)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
            ax = axes[1, col]
            sx = (x >= x0) & (x <= x1)
            sy = (y >= y0) & (y <= y1)
            im = ax.pcolormesh(x[sx], y[sy], I[np.ix_(sx, sy)].T, cmap="magma",
                               vmin=0, vmax=I_max, shading="gouraud",
                               rasterized=True)
            ax.set_title(rf"$|E_z|^2/I_\mathrm{{inc}}$ in the square"
                         f"\nV = {V:.2f}, two-wave fraction = {frac:.2f}",
                         fontsize=11)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(
            rf"Index profile test, $\lambda={wavelength:g}\,\mu m$ "
            "(bottom row: common colour scale)", fontsize=13)
        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR,
                           f"profile_test_lambda_{wavelength:g}um.png")
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve", action="store_true",
                        help="run the missing simulations before analysing")
    args = parser.parse_args()
    if args.solve:
        solve_all()
    analyse()


if __name__ == "__main__":
    main()
