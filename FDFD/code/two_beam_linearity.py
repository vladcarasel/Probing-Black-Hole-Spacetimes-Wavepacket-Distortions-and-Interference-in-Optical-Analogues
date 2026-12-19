"""Two-beam fringe spacing against wavelength.

The geodesics, hence the crossing angle and the index at the crossing point,
do not depend on the wavelength, so Eq. (Lambda) predicts a spacing
proportional to lambda with a slope fixed in advance:
Lambda / lambda = 1 / (2 n sin(theta/2)), with nothing fitted. This script
solves the two-beam setup of two_beam_interference.py at several wavelengths
on a converged grid and measures the spacing as in measured_spacing().

Usage:
    python two_beam_linearity.py --solve
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import splu

# Imported first: it puts General/ and the ray-tracing code on sys.path.
import two_beam_interference as T
from cases import kn_auto_P_min
from fdfd import FDFD2D
from plots_fdfd import M, N_ANNULI_KN, P0
from ray_tracing_snell import build_kn_annuli
from two_beam_convergence import _geodesic
import fringe_measure as F


WAVELENGTHS = (0.6, 0.8, 1.0, 1.3, 1.6)
RESOLUTION = 20
PML_THICKNESS = 1.2       # in wavelengths
OUTPUT_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "fdfd_two_beam_linearity"))


def _run_path(wavelength):
    return os.path.join(OUTPUT_DIR, f"fields_lambda_{wavelength:g}um.npz")


def solve(wavelength, geodesic):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, T.B_INF)
    edges, n_values = build_kn_annuli(
        T.A, T.RHO_Q, T.B_INF, T.ELL_SIGN, p_min, P0, N_ANNULI_KN
    )
    domain = max(60 * wavelength, T.MIN_DOMAIN)
    fdfd = FDFD2D(domain, domain, wavelength / RESOLUTION, wavelength,
                  int(round(PML_THICKNESS * RESOLUTION)))
    fdfd.set_annular_permittivity(
        0.0, 0.0, edges * M, n_values, n_values[-1] ** 2 - 1j * np.pi,
    )
    fdfd.set_gaussian_beam_source(T.B_INF * M, wavelength / 2, P0 * M)
    J_R = fdfd.J_z.copy()
    fdfd.set_gaussian_beam_source(-T.B_INF * M, wavelength / 2, P0 * M)
    J_L = fdfd.J_z.copy()
    lu = splu(fdfd.build_system()[0])
    shape = (fdfd.Nx, fdfd.Ny)
    E_L = lu.solve(-J_L.ravel()).reshape(shape)
    E_R = lu.solve(-J_R.ravel()).reshape(shape)
    # Keep the region around the crossing point; the spacing is measured
    # with fringe_measure (inside the annulus containing the crossing).
    sx = np.abs(fdfd.x) <= 6.0
    sy = (fdfd.y >= 5.0) & (fdfd.y <= 17.0)
    np.savez_compressed(_run_path(wavelength), wavelength=wavelength,
                        x=fdfd.x[sx], y=fdfd.y[sy],
                        E_L=E_L[np.ix_(sx, sy)].astype(np.complex64),
                        E_R=E_R[np.ix_(sx, sy)].astype(np.complex64))
    spacing = F.measured(fdfd.x[sx], fdfd.y[sy], E_L[np.ix_(sx, sy)],
                         E_R[np.ix_(sx, sy)], T.B_INF, wavelength)
    print(f"lambda = {wavelength:g} um, grid {fdfd.Nx} x {fdfd.Ny}: "
          f"spacing {spacing:.4f} um", flush=True)


def analyse():
    lams = np.array(WAVELENGTHS)
    rows = []
    for lam in lams:
        d = np.load(_run_path(lam))
        rows.append(F.report(d["x"], d["y"], d["E_L"].astype(complex),
                             d["E_R"].astype(complex), T.B_INF, float(lam)))
    rows = np.array(rows)
    slope = F.predicted(T.B_INF, 1.0)
    print(f"predicted Lambda/lambda = {slope:.4f} (index at the crossing)")
    for lam, (m, u, p) in zip(lams, rows):
        print(f"  lambda = {lam:g}: measured {m:.4f} +- {u:.4f} um, "
              f"Lambda/lambda = {m / lam:.4f} ({100 * (m / p - 1):+.1f}%)")
    fig, ax = plt.subplots(figsize=(6.5, 4.8), facecolor="white")
    lam_line = np.linspace(0, lams.max() * 1.1, 50)
    ax.plot(lam_line, slope * lam_line, "--", color="C3",
            label="predicted, no free parameter")
    ax.errorbar(lams, rows[:, 0], yerr=rows[:, 1], fmt="o", color="C0",
                ms=6, capsize=3, label="FDFD")
    ax.set_xlim(0, lam_line[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$\lambda$ [μm]")
    ax.set_ylabel(r"fringe spacing $\Lambda$ [μm]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "two_beam_linearity.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", action="store_true")
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if args.solve:
        geodesic = _geodesic()
        for wavelength in WAVELENGTHS:
            if not os.path.exists(_run_path(wavelength)):
                solve(wavelength, geodesic)
    analyse()


if __name__ == "__main__":
    main()
