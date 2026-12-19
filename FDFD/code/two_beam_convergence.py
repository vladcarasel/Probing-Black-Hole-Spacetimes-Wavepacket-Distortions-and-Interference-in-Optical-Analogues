"""Grid convergence of the two-beam fringe spacing.

Repeats the setup of two_beam_interference.py (extremal Reissner-Nordstrom,
b_inf = 5.4, 21 annuli, both absorbing channels present) on grids of
increasing resolution, and measures the fringe spacing of the interference
term 2 Re(E_L conj(E_R)) along the horizontal line through the geodesic
crossing point, exactly as two_beam_interference.measured_spacing does.

The PML is kept at a fixed physical thickness of PML_THICKNESS wavelengths, so
that only the grid changes between runs. The prediction from the null
geodesics, Lambda = lambda / (2 n sin(theta/2)), does not depend on the grid.

Usage:
    python two_beam_convergence.py --solve   # run the simulations
    python two_beam_convergence.py           # analyse saved runs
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
from geodesics import kerr_newman_geodesic_xy
from plots_fdfd import M, N_ANNULI_KN, P0, _geodesic_rotated_xy
from ray_tracing_snell import build_kn_annuli


WAVELENGTH = 1.0
RESOLUTIONS = (10, 15, 20, 25)
PML_THICKNESS = 1.2       # in wavelengths: 12 cells at the standard lambda/10
# Eq. (Lambda) with the two indices met along the line through the crossing
# point (n = 1.118 at the crossing, 1.089 in the next annulus), in um.
PREDICTED_RANGE = (0.4695, 0.4818)
OUTPUT_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "fdfd_two_beam_convergence"))


def _run_path(resolution):
    return os.path.join(OUTPUT_DIR, f"two_beam_res_{resolution:g}.npz")


def _geodesic():
    p_min = kn_auto_P_min(T.A, T.RHO_Q, T.B_INF)
    _, _, rho, phi = kerr_newman_geodesic_xy(
        T.A, T.RHO_Q, T.B_INF, T.ELL_SIGN, P0, p_min + 0.01
    )
    return _geodesic_rotated_xy(rho, phi, T.B_INF, P0, M)


def solve(resolution):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, T.B_INF)
    edges, n_values = build_kn_annuli(
        T.A, T.RHO_Q, T.B_INF, T.ELL_SIGN, p_min, P0, N_ANNULI_KN
    )
    domain = max(60 * WAVELENGTH, T.MIN_DOMAIN)
    n_pml = int(round(PML_THICKNESS * resolution))
    fdfd = FDFD2D(domain, domain, WAVELENGTH / resolution, WAVELENGTH, n_pml)
    print(f"{resolution:g} points per wavelength, {n_pml} PML cells, "
          f"grid {fdfd.Nx} x {fdfd.Ny}", flush=True)
    fdfd.set_annular_permittivity(
        0.0, 0.0, edges * M, n_values, n_values[-1] ** 2 - 1j * np.pi,
    )
    # Each call adds that beam's absorbing walls to eps_r and replaces J_z,
    # so after both calls the geometry holds both channels.
    fdfd.set_gaussian_beam_source(T.B_INF * M, WAVELENGTH / 2, P0 * M)
    J_R = fdfd.J_z.copy()
    fdfd.set_gaussian_beam_source(-T.B_INF * M, WAVELENGTH / 2, P0 * M)
    J_L = fdfd.J_z.copy()
    A_mat, _ = fdfd.build_system()
    lu = splu(A_mat)
    shape = (fdfd.Nx, fdfd.Ny)
    E_L = lu.solve(-J_L.ravel()).reshape(shape)
    E_R = lu.solve(-J_R.ravel()).reshape(shape)
    # Keep the region above the black hole, with a margin.
    sx = np.abs(fdfd.x) <= 8.0
    sy = (fdfd.y >= 2.0) & (fdfd.y <= 18.0)
    np.savez_compressed(
        _run_path(resolution), x=fdfd.x[sx], y=fdfd.y[sy],
        E_L=E_L[np.ix_(sx, sy)].astype(np.complex64),
        E_R=E_R[np.ix_(sx, sy)].astype(np.complex64),
        eps_r=fdfd.eps_r[np.ix_(sx, sy)],
    )


def plot(geodesic, rows):
    # Top: interference term above the black hole at each resolution, on a
    # common colour scale. Bottom left: profiles along the line through the
    # crossing point. Bottom right: measured spacing against resolution, with
    # the range predicted from the two indices along that line.
    X, Y = geodesic
    x0, x1, y0, y1 = T.TOP_SQUARE
    fig = plt.figure(figsize=(4.2 * len(RESOLUTIONS), 8.6), facecolor="white")
    grid = fig.add_gridspec(2, len(RESOLUTIONS), height_ratios=(1, 0.8))
    cmax = 1.0
    ax_prof = fig.add_subplot(grid[1, :len(RESOLUTIONS) // 2 + 1])
    ax_conv = fig.add_subplot(grid[1, len(RESOLUTIONS) // 2 + 1:])
    for col, (resolution, x, y, cross, y_c, measured, _, _) in enumerate(rows):
        sx = (x >= x0) & (x <= x1)
        sy = (y >= y0) & (y <= y1)
        ax = fig.add_subplot(grid[0, col])
        ax.pcolormesh(x[sx], y[sy], cross[np.ix_(sx, sy)].T, cmap="bwr",
                      vmin=-cmax, vmax=cmax, shading="gouraud", rasterized=True)
        for sign in (1, -1):
            ax.plot(sign * X, Y, color="0.4", lw=1.0, ls="--")
        ax.plot(0, y_c, "+", color="lime", ms=14, mew=2)
        ax.axhline(y_c, color="green", lw=0.8)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(rf"$\lambda/\Delta x={resolution:g}$", fontsize=12)
        ax.set_xlabel("μm")
        ax.set_ylabel("μm")
        iy = np.argmin(np.abs(y - y_c))
        line = np.abs(x) <= 4.0
        ax_prof.plot(x[line], cross[line, iy], lw=1.2,
                     label=rf"$\lambda/\Delta x={resolution:g}$")
    ax_prof.set_xlabel(r"$x$ [μm] (line through the crossing point)")
    ax_prof.set_ylabel(r"$2\,\mathrm{Re}(E_L E_R^*)/\max(|E_L|^2+|E_R|^2)$")
    ax_prof.legend(fontsize=9, ncol=2)
    ax_prof.grid(alpha=0.3)
    resolutions = [r[0] for r in rows]
    import fringe_measure as F
    meas = [F.report(r[1], r[2], r[6], r[7], T.B_INF, WAVELENGTH) for r in rows]
    ax_conv.errorbar(resolutions, [m[0] for m in meas], yerr=[m[1] for m in meas],
                     fmt="o-", color="C0", capsize=3, label="measured")
    ax_conv.axhline(meas[0][2], color="C3", ls="--",
                    label="predicted (index at the crossing)")
    ax_conv.set_xlabel(r"$\lambda/\Delta x$")
    ax_conv.set_ylabel(r"fringe spacing $\Lambda$ [μm]")
    ax_conv.set_ylim(0.46, 0.50)
    ax_conv.legend(fontsize=9)
    ax_conv.grid(alpha=0.3)
    fig.suptitle(rf"Two-beam interference, $\lambda={WAVELENGTH:g}\,\mu m$: "
                 "grid convergence (PML of fixed thickness "
                 rf"${PML_THICKNESS:g}\lambda$)", fontsize=13)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "two_beam_convergence.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def analyse():
    geodesic = _geodesic()
    rows = []
    print(f"{'res':>5} {'measured':>9} {'predicted':>10} {'diff':>7}")
    for resolution in RESOLUTIONS:
        d = np.load(_run_path(resolution))
        x, y = d["x"], d["y"]
        grid = type("Grid", (), {})()
        grid.x, grid.y, grid.eps_r, grid.dx = x, y, d["eps_r"], x[1] - x[0]
        y_c, _, _, _, predicted = T.crossing_prediction(grid, geodesic)
        E_L = d["E_L"].astype(complex)
        E_R = d["E_R"].astype(complex)
        cross = 2 * np.real(E_L * np.conj(E_R))
        measured = T.measured_spacing(grid, cross, y_c)
        # The source is defined per grid cell, so the field amplitude
        # changes with the grid: normalise by the incoherent intensity.
        x0, x1, y0, y1 = T.TOP_SQUARE
        sq = ((x[:, None] >= x0) & (x[:, None] <= x1)
              & (y[None, :] >= y0) & (y[None, :] <= y1))
        cross = cross / (np.abs(E_L) ** 2 + np.abs(E_R) ** 2)[sq].max()
        print(f"{resolution:5g} {measured:9.4f} {predicted:10.4f} "
              f"{100 * (measured / predicted - 1):+6.1f}%", flush=True)
        rows.append((resolution, x, y, cross, y_c, measured, E_L, E_R))
    plot(geodesic, rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve", action="store_true",
                        help="run the missing simulations before analysing")
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if args.solve:
        for resolution in RESOLUTIONS:
            if not os.path.exists(_run_path(resolution)):
                solve(resolution)
    analyse()


if __name__ == "__main__":
    main()
