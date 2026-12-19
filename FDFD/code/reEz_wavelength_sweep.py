"""Generate Kerr-Newman FDFD Re(E_z) diagrams across wavelengths."""

import argparse
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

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
    M,
    N_ANNULI_KN,
    N_PML,
    P0,
    RESOLUTION,
    _geodesic_rotated_xy,
    _decorate_phase_panel,
    _plot_phase_panel,
)
from ray_tracing_snell import build_kn_annuli


WAVELENGTHS = (0.3, 0.6, 1.0, 1.3, 1.6, 2.0)
A = 0.0
RHO_Q = 1.0
B_INF = 5.4
ELL_SIGN = 1
# Region of interest (x_min, x_max, y_min, y_max) in um: below the black hole,
# where the deflected and scattered waves cross.
SQUARE = (-5.0, 5.0, -15.0, -5.0)
# Re(E_z)/max|E_z| colour limit for the zoomed square, shared by all
# wavelengths so the panels can be compared directly.
SQUARE_VMAX = 0.15
# Smallest physical domain (um): leaves a margin between the 30 um lens and
# the PML when 60 wavelengths would be too small.
MIN_DOMAIN = 40.0
OUTPUT_DIR = os.path.abspath(
    os.path.join(_CODE_DIR, "..", "results", "fdfd_ReEz_lambda_square")
)


def _draw_square(ax, **kwargs):
    x0, x1, y0, y1 = SQUARE
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, **kwargs))


def _field_figure(fdfd, wavelength, edges, geodesic_xy, circles, zoom):
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
    if zoom:
        im = _plot_phase_panel(ax, fdfd, mode="real", vmax_re=SQUARE_VMAX)
    else:
        im = _plot_phase_panel(ax, fdfd, mode="real")
    if zoom:
        # Circle labels would sit outside the zoomed axes and the subtitle
        # would cover the field; the title already carries lambda.
        circles = [(R, c, ls, None, ang) for R, c, ls, _, ang in circles]
        subtitle = ""
    else:
        subtitle = (rf"$\lambda={wavelength:g}\,\mu m$, "
                    rf"$\hat{{a}}={A:g}$, $\rho_Q={RHO_Q:g}$, "
                    rf"$\hat{{b}}_\infty={B_INF:g}$")
    _decorate_phase_panel(
        ax, fdfd, "", subtitle, edges, M, geodesic_xy, circles,
    )
    if zoom:
        ax.set_xlim(SQUARE[0], SQUARE[1])
        ax.set_ylim(SQUARE[2], SQUARE[3])
        title = (rf"FDFD $\mathrm{{Re}}(E_z)$ in square "
                 rf"$x\in[{SQUARE[0]:g},{SQUARE[1]:g}]$, "
                 rf"$y\in[{SQUARE[2]:g},{SQUARE[3]:g}]$ μm, "
                 rf"$\lambda={wavelength:g}\,\mu m$")
    else:
        _draw_square(ax, edgecolor="black", lw=2.0, ls="--")
        title = (rf"FDFD $\mathrm{{Re}}(E_z)$: extremal Reissner–Nordström, "
                 rf"$\lambda={wavelength:g}\,\mu m$")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(r"$\mathrm{Re}(E_z)/\max|E_z|$")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    suffix = "square" if zoom else "full"
    output = os.path.join(
        OUTPUT_DIR, f"ReEz_lambda_{wavelength:g}um_{suffix}.png"
    )
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output}", flush=True)


def _solve(wavelength, edges, n_values):
    domain_width = max(60 * wavelength, MIN_DOMAIN)
    dx = wavelength / RESOLUTION
    fdfd = FDFD2D(domain_width, domain_width, dx, wavelength, N_PML)
    print(f"  grid {fdfd.Nx} x {fdfd.Ny}, domain {domain_width:g} um",
          flush=True)
    fdfd.set_annular_permittivity(
        0.0,
        0.0,
        edges * M,
        n_values,
        n_values[-1] ** 2 - 1j * np.pi,
    )
    fdfd.set_gaussian_beam_source(
        B_INF * M,
        wavelength / 2,
        P0 * M,
    )
    if not np.any(fdfd.J_z):
        raise RuntimeError(
            f"The source is outside the computational grid at "
            f"lambda={wavelength:g} um"
        )
    fdfd.solve()
    # Keep the raw field so fringe spacings can be measured afterwards.
    np.savez_compressed(
        _field_path(wavelength),
        x=fdfd.x, y=fdfd.y, E_z=fdfd.E_z, eps_r=fdfd.eps_r,
        wavelength=wavelength,
    )
    return fdfd


def _field_path(wavelength):
    return os.path.join(OUTPUT_DIR, f"Ez_lambda_{wavelength:g}um.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wavelengths", nargs="*", type=float, default=WAVELENGTHS,
        help="wavelengths in um (default: %(default)s)",
    )
    parser.add_argument(
        "--from-saved", action="store_true",
        help="redraw the figures from saved Ez_lambda_*.npz instead of solving",
    )
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    p_min = kn_auto_P_min(A, RHO_Q, B_INF)
    edges, n_values = build_kn_annuli(
        A, RHO_Q, B_INF, ELL_SIGN, p_min, P0, N_ANNULI_KN
    )
    _, _, rho_geo, phi_geo = kerr_newman_geodesic_xy(
        A, RHO_Q, B_INF, ELL_SIGN, P0, p_min + 0.01
    )
    geodesic_xy = _geodesic_rotated_xy(rho_geo, phi_geo, B_INF, P0, M)
    horizon = (1 + np.sqrt(1 - A**2 - RHO_Q**2)) * M
    circles = [
        (P0 * M, "#444444", "-", None, 0),
        (2 * M, "#0066aa", "-", r"$R_S$", 30),
        (horizon, "#cc3366", "--", r"$R_h$", 120),
        (p_min * M, "#666666", ":", r"$R_\min$", 200),
    ]

    for wavelength in args.wavelengths:
        if args.from_saved:
            print(f"Redrawing lambda={wavelength:g} um from saved field",
                  flush=True)
            # The plotting helpers only read x, y and E_z.
            fdfd = SimpleNamespace(**np.load(_field_path(wavelength)))
        else:
            print(
                f"Running FDFD Re(E_z) case: lambda={wavelength:g} um, "
                f"a={A:g}, rho_Q={RHO_Q:g}, b_inf={B_INF:g}, "
                f"P_min={p_min:g}",
                flush=True,
            )
            fdfd = _solve(wavelength, edges, n_values)
        for zoom in (False, True):
            _field_figure(fdfd, wavelength, edges, geodesic_xy, circles, zoom)


if __name__ == "__main__":
    main()
