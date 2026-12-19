"""Two mirror-symmetric Gaussian beams: isolate their mutual interference.

The right beam is the usual one (x = +b_inf*M, travelling up); the left beam is
its mirror image (x = -b_inf*M). In the non-rotating case the right beam bends
anticlockwise and the left one clockwise, so they meet on the symmetry axis
near the top of the lens.

FDFD is linear, so the field of both beams is exactly E_L + E_R and there is
no "interaction field". The interaction shows up in the intensity:

    |E_L + e^{i phi} E_R|^2 - |E_L|^2 - |E_R|^2 = 2 Re(E_L conj(e^{i phi} E_R))

which is the pure interference term between the two beams.

Runs (lambda = WAVELENGTH): both beams' absorbing channel walls are present in
every run, only the sources differ. The system is factorised once and solved
for the left source and the right source; an independent solve with both
sources on checks that E_both = E_L + E_R.

Outputs (results/fdfd_two_beam/):
* two_beam_full.png    full frame: incoherent sum, coherent sum, cross term;
* two_beam_square.png  the same three panels in the top square, with the
                       ray-tracing crossing point and predicted fringe spacing;
* two_beam_phase.png   the relative source phase phi scanned: the fringes
                       must slide by one spacing per 2 pi;
* two_beam_fields.npz  E_L, E_R for further analysis.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import splu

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
from geodesics import kerr_newman_geodesic_xy
from plots_fdfd import (
    M, N_ANNULI_KN, N_PML, P0, RESOLUTION, _add_annulus_edges,
    _geodesic_rotated_xy,
)
from ray_tracing_snell import build_kn_annuli
from reEz_wavelength_sweep import A, B_INF, ELL_SIGN, MIN_DOMAIN, RHO_Q


WAVELENGTH = 1.0
TOP_SQUARE = (-5.0, 5.0, 5.0, 15.0)       # x_min, x_max, y_min, y_max (um)
PHASES = np.linspace(0, 2 * np.pi, 9)     # relative phase of the right beam
PHASES_SHOWN = (0, np.pi / 2, np.pi, 3 * np.pi / 2)   # profiles
# Maps in the phase figure; phi = 0 is already the interference panel of
# two_beam_square.png, so it is not repeated.
PHASES_MAPPED = (np.pi / 2, np.pi, 3 * np.pi / 2)
OUTPUT_DIR = os.path.abspath(
    os.path.join(_CODE_DIR, "..", "results", "fdfd_two_beam")
)


def solve():
    p_min = kn_auto_P_min(A, RHO_Q, B_INF)
    edges, n_values = build_kn_annuli(
        A, RHO_Q, B_INF, ELL_SIGN, p_min, P0, N_ANNULI_KN
    )
    domain = max(60 * WAVELENGTH, MIN_DOMAIN)
    fdfd = FDFD2D(domain, domain, WAVELENGTH / RESOLUTION, WAVELENGTH, N_PML)
    fdfd.set_annular_permittivity(
        0.0, 0.0, edges * M, n_values, n_values[-1] ** 2 - 1j * np.pi,
    )
    # Each call adds that beam's absorbing walls to eps_r and replaces J_z,
    # so after both calls the geometry holds both channels.
    fdfd.set_gaussian_beam_source(B_INF * M, WAVELENGTH / 2, P0 * M)
    J_R = fdfd.J_z.copy()
    fdfd.set_gaussian_beam_source(-B_INF * M, WAVELENGTH / 2, P0 * M)
    J_L = fdfd.J_z.copy()

    A_mat, _ = fdfd.build_system()
    lu = splu(A_mat)
    shape = (fdfd.Nx, fdfd.Ny)
    E_L = lu.solve(-J_L.ravel()).reshape(shape)
    E_R = lu.solve(-J_R.ravel()).reshape(shape)

    # Independent check of linearity / bookkeeping.
    fdfd.J_z = J_L + J_R
    E_both = fdfd.solve()
    err = np.abs(E_both - E_L - E_R).max() / np.abs(E_both).max()
    mirror = (np.abs(E_L - E_R[::-1, :]).max() / np.abs(E_R).max())
    print(f"linearity check: max|E_both - E_L - E_R| / max|E_both| = {err:.2e}")
    print(f"mirror check:    max|E_L(x) - E_R(-x)| / max|E_R|      = {mirror:.2e}")

    _, _, rho, phi = kerr_newman_geodesic_xy(
        A, RHO_Q, B_INF, ELL_SIGN, P0, p_min + 0.01
    )
    X, Y = _geodesic_rotated_xy(rho, phi, B_INF, P0, M)
    return fdfd, edges, E_L, E_R, (X, Y)


def crossing_prediction(fdfd, geodesic):
    #Crossing point of the two geodesics (on x = 0 by symmetry), crossing
    #angle, local index there and the predicted fringe spacing.
    X, Y = geodesic
    i = np.where(np.diff(np.sign(X)) != 0)[0][0]
    t = X[i] / (X[i] - X[i + 1])
    y_c = Y[i] + t * (Y[i + 1] - Y[i])
    direction = np.arctan2(Y[i + 1] - Y[i], X[i + 1] - X[i])
    # Right beam travels at `direction`, the left one at pi - direction.
    theta = abs(2 * direction - np.pi)
    ix = np.argmin(np.abs(fdfd.x))
    iy = np.argmin(np.abs(fdfd.y - y_c))
    n_local = np.sqrt(fdfd.eps_r[ix, iy].real)
    spacing = WAVELENGTH / (2 * n_local * np.sin(theta / 2))
    return y_c, np.degrees(direction), np.degrees(theta), n_local, spacing


def measured_spacing(fdfd, cross, y_c, half_width=4.0):
    #Dominant period of the cross term along the horizontal line through the
    #crossing point (fringes run vertically there by symmetry).
    iy = np.argmin(np.abs(fdfd.y - y_c))
    sel = np.abs(fdfd.x) <= half_width
    profile = cross[sel, iy] * np.hanning(sel.sum())
    N = 1 << 14
    P = np.abs(np.fft.rfft(profile - profile.mean(), N)) ** 2
    k = np.fft.rfftfreq(N, fdfd.dx)
    P[k < 1 / (4 * WAVELENGTH)] = 0
    return 1 / k[P.argmax()]


def _panels(fig, axes, fdfd, E_L, E_R, region, geodesic, edges, marker=None):
    x, y = fdfd.x, fdfd.y
    x0, x1, y0, y1 = region
    sx = (x >= x0) & (x <= x1)
    sy = (y >= y0) & (y <= y1)
    I_inc = np.abs(E_L) ** 2 + np.abs(E_R) ** 2
    I_coh = np.abs(E_L + E_R) ** 2
    cross = 2 * np.real(E_L * np.conj(E_R))
    vmax = np.percentile(I_coh[np.ix_(sx, sy)], 99)
    cmax = np.percentile(np.abs(cross[np.ix_(sx, sy)]), 99)
    X, Y = geodesic
    for ax, field, cmap, vmin, vm, title in [
        (axes[0], I_inc, "magma", 0, vmax,
         r"incoherent sum $|E_L|^2+|E_R|^2$"),
        (axes[1], I_coh, "magma", 0, vmax,
         r"coherent sum $|E_L+E_R|^2$"),
        (axes[2], cross, "bwr", -cmax, cmax,
         r"interference term $2\,\mathrm{Re}(E_L E_R^*)$"),
    ]:
        im = ax.pcolormesh(x[sx], y[sy], field[np.ix_(sx, sy)].T, cmap=cmap,
                           vmin=vmin, vmax=vm, shading="gouraud",
                           rasterized=True)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _add_annulus_edges(ax, edges, M)
        for sign in (1, -1):
            ax.plot(sign * X, Y, color="0.5", lw=1.0, ls="--")
        if marker is not None:
            ax.plot(*marker, "+", color="lime", ms=14, mew=2)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("μm")
        ax.set_ylabel("μm")
    return cross


def main():
    global RESOLUTION, N_PML, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resolution", type=float, default=RESOLUTION,
                        help="grid points per wavelength (default: %(default)s); "
                             "the PML is kept at 1.2 wavelengths and the "
                             "outputs go to results/fdfd_two_beam_res<N>/ "
                             "unless the default is used")
    args = parser.parse_args()
    if args.resolution != RESOLUTION:
        RESOLUTION = args.resolution
        N_PML = int(round(1.2 * RESOLUTION))
        OUTPUT_DIR = OUTPUT_DIR + f"_res{RESOLUTION:g}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fdfd, edges, E_L, E_R, geodesic = solve()
    scale = np.abs(E_L + E_R).max()
    E_L, E_R = E_L / scale, E_R / scale
    np.savez_compressed(os.path.join(OUTPUT_DIR, "two_beam_fields.npz"),
                        x=fdfd.x, y=fdfd.y, E_L=E_L, E_R=E_R,
                        eps_r=fdfd.eps_r, wavelength=WAVELENGTH)

    y_c, direction, theta, n_local, spacing_pred = crossing_prediction(
        fdfd, geodesic)
    cross = 2 * np.real(E_L * np.conj(E_R))
    spacing_meas = measured_spacing(fdfd, cross, y_c)
    print(f"ray tracing: crossing at (0, {y_c:.2f}) um, right beam at "
          f"{direction:.1f} deg, crossing angle {theta:.1f} deg, "
          f"n = {n_local:.3f}")
    print(f"fringe spacing: predicted {spacing_pred:.3f} um, "
          f"measured {spacing_meas:.3f} um "
          f"({100 * (spacing_meas / spacing_pred - 1):+.1f}%)")

    full = (-15.0, 15.0, -15.0, 15.0)
    for region, name, marker in [
        (full, "two_beam_full.png", None),
        (TOP_SQUARE, "two_beam_square.png", (0.0, y_c)),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(20, 6.6), facecolor="white")
        _panels(fig, axes, fdfd, E_L, E_R, region, geodesic, edges, marker)
        if region is full:
            x0, x1, y0, y1 = TOP_SQUARE
            for ax in axes:
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           fill=False, ec="lime", lw=1.5,
                                           ls="--"))
        subtitle = (
            f"crossing (+) at (0, {y_c:.2f}) μm, θ = {theta:.1f}°, "
            f"n = {n_local:.3f}: predicted spacing {spacing_pred:.3f} μm, "
            f"measured {spacing_meas:.3f} μm" if marker else
            "grey dashed: geodesics of the two beams; green: top square")
        fig.suptitle(
            rf"Two mirror beams, $\lambda={WAVELENGTH:g}\,\mu m$, in phase. "
            + subtitle, fontsize=13)
        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, name)
        fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {out}")

    plot_phase_scan(fdfd, E_L, E_R, y_c, spacing_pred)


def _phase_convention(fdfd, E_R):
    #+1 if waves go as exp(-i k.r), -1 if exp(+i k.r): sign of the phase
    #step along the incoming right beam, which travels towards +y.
    ix = np.argmin(np.abs(fdfd.x - B_INF * M))
    e = E_R[ix, (fdfd.y > -14) & (fdfd.y < -8)]
    return -1 if np.sum(np.imag(np.conj(e[:-1]) * e[1:])) > 0 else 1


def plot_phase_scan(fdfd, E_L, E_R, y_c, spacing_pred):
    x, y = fdfd.x, fdfd.y
    x0, x1, y0, y1 = TOP_SQUARE
    sx = (x >= x0) & (x <= x1)
    sy = (y >= y0) & (y <= y1)
    iy = np.argmin(np.abs(y - y_c))
    line = np.abs(x) <= 3.0

    fig = plt.figure(figsize=(20, 10.5), facecolor="white")
    grid = fig.add_gridspec(2, 6)
    # Same colour scale as the phi = 0 interference panel.
    cross0 = 2 * np.real(E_L * np.conj(E_R))
    cmax = np.percentile(np.abs(cross0[np.ix_(sx, sy)]), 99)
    for col, ph in enumerate(PHASES_MAPPED):
        cross = 2 * np.real(E_L * np.conj(np.exp(1j * ph) * E_R))
        ax = fig.add_subplot(grid[0, 2 * col:2 * col + 2])
        ax.pcolormesh(x[sx], y[sy], cross[np.ix_(sx, sy)].T, cmap="bwr",
                      vmin=-cmax, vmax=cmax, shading="gouraud",
                      rasterized=True)
        ax.axhline(y_c, color="lime", lw=1)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_aspect("equal")
        ax.set_title(rf"$2\,\mathrm{{Re}}(E_L\,(e^{{i\varphi}}E_R)^*)$, "
                     rf"$\varphi={ph / np.pi:g}\pi$", fontsize=12)
        ax.set_xlabel("μm")
        ax.set_ylabel("μm")

    # Fringe shift along the green line, from the phase of the cross term's
    # dominant spatial frequency.
    ax = fig.add_subplot(grid[1, :3])
    k_f = 2 * np.pi / spacing_pred
    shifts = []
    for ph in PHASES:
        cross = 2 * np.real(E_L * np.conj(np.exp(1j * ph) * E_R))
        profile = cross[line, iy]
        if np.any(np.isclose(ph, PHASES_SHOWN)):
            ax.plot(x[line], profile, lw=1.2,
                    label=rf"$\varphi={ph / np.pi:.2g}\pi$")
        shifts.append(np.angle(np.sum(profile * np.exp(-1j * k_f * x[line]))))
    ax.set_xlabel("x [μm] along the green line")
    ax.set_ylabel("interference term")
    ax.legend(fontsize=9, ncol=4)
    ax.grid(alpha=0.3)
    ax.set_title("interference term along the crossing line", fontsize=12)

    ax = fig.add_subplot(grid[1, 3:])
    shifts = np.unwrap(shifts)
    shift_um = -(shifts - shifts[0]) / k_f
    slope = np.polyfit(PHASES, shift_um, 1)[0]
    # Direction of the shift. With waves ~ exp(-s i k.r) (s = +1 or -1, read
    # off the incoming right beam), E_L ~ exp(-s i k_L.r), E_R ~ exp(-s i k_R.r)
    # and the cross term ~ cos(s (k_R - k_L).r - phi). Here (k_R - k_L).x < 0
    # (the right beam travels towards -x at the crossing), so the maxima move
    # by s * (-1) * phi / |dk| = -s * spacing * phi / (2 pi).
    s_conv = _phase_convention(fdfd, E_R)
    ax.plot(PHASES / np.pi, shift_um, "o", color="C0", label="measured")
    ax.plot(PHASES / np.pi, -s_conv * PHASES * spacing_pred / (2 * np.pi),
            "--", color="C3",
            label="interference prediction: one spacing per 2π")
    ax.set_xlabel(r"relative phase $\varphi/\pi$")
    ax.set_ylabel("fringe shift [μm]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title(f"fringe shift vs phase: {slope * 2 * np.pi:+.3f} μm per 2π "
                 f"(predicted {-s_conv * spacing_pred:+.3f})", fontsize=12)
    print(f"phase scan: fringes shift {abs(slope) * 2 * np.pi:.3f} um per 2 pi")

    fig.suptitle(rf"Relative phase scan, $\lambda={WAVELENGTH:g}\,\mu m$",
                 fontsize=13)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "two_beam_phase.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
