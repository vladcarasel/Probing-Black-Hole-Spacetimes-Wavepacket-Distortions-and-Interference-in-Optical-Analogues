"""FDFD field maps for the path-change and impact-parameter tests.

Same settings as two_beam_tests.py (lambda = 1 um, lambda/20). Saves the
fields and plots, with the panels of two_beam_interference.py:
* impact_b<b>.png: incoherent sum, coherent sum and interference term, over
  the full domain and around the crossing point, for each b_inf;
* path_change_maps.png: coherent sum and interference term around the
  crossing point for several displacements delta of the right source.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import two_beam_interference as T
from two_beam_tests import (B_VALUES, OUTPUT_DIR, RESOLUTION, WAVELENGTH,
                            setup)
from cases import kn_auto_P_min
from plots_fdfd import M, N_ANNULI_KN, P0
from ray_tracing_snell import build_kn_annuli

DELTAS_SHOWN = (0.0, 0.25, 0.5, 0.75, 1.0)
FULL = (-15.0, 15.0, -15.0, 15.0)


def _edges(b):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b)
    return build_kn_annuli(T.A, T.RHO_Q, b, T.ELL_SIGN, p_min, P0,
                           N_ANNULI_KN)[0]


def impact_maps():
    for b in B_VALUES:
        fdfd, J_L, J_R, lu, geodesic = setup(b)
        shape = (fdfd.Nx, fdfd.Ny)
        E_L = lu.solve(-J_L.ravel()).reshape(shape)
        E_R = lu.solve(-J_R.ravel()).reshape(shape)
        scale = np.abs(E_L + E_R).max()
        E_L, E_R = E_L / scale, E_R / scale
        np.savez_compressed(os.path.join(OUTPUT_DIR, f"fields_b{b:g}.npz"),
                            x=fdfd.x, y=fdfd.y, E_L=E_L.astype(np.complex64),
                            E_R=E_R.astype(np.complex64))
        y_c = T.crossing_prediction(fdfd, geodesic)[0]
        zoom = (-5.0, 5.0, y_c - 5.0, y_c + 5.0)
        fig, axes = plt.subplots(2, 3, figsize=(20, 13), facecolor="white")
        T._panels(fig, axes[0], fdfd, E_L, E_R, FULL, geodesic, _edges(b))
        T._panels(fig, axes[1], fdfd, E_L, E_R, zoom, geodesic, _edges(b),
                  marker=(0.0, y_c))
        for ax in axes[1]:
            ax.axhline(y_c, color="lime", lw=0.8)
        fig.suptitle(rf"Two beams, $\hat b_\infty={b:g}$, "
                     rf"$\lambda={WAVELENGTH:g}\,\mu m$, "
                     rf"$\Delta x=\lambda/{RESOLUTION}$. Top: full domain; "
                     "bottom: around the geodesic crossing point (+), "
                     "green: measurement line", fontsize=14)
        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, f"impact_b{b:g}.png")
        fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {out}", flush=True)


def path_maps():
    fdfd, J_L, J_R, lu, geodesic = setup(5.4)
    shape = (fdfd.Nx, fdfd.Ny)
    y_c = T.crossing_prediction(fdfd, geodesic)[0]
    E_L = lu.solve(-J_L.ravel()).reshape(shape)
    x, y = fdfd.x, fdfd.y
    x0, x1, y0, y1 = (-5.0, 5.0, y_c - 5.0, y_c + 5.0)
    sx = (x >= x0) & (x <= x1)
    sy = (y >= y0) & (y <= y1)
    fig, axes = plt.subplots(2, len(DELTAS_SHOWN),
                             figsize=(4.2 * len(DELTAS_SHOWN), 8.4),
                             facecolor="white")
    saved = {}
    vmax = cmax = None
    for col, d in enumerate(DELTAS_SHOWN):
        J = np.roll(J_R, int(round(d * RESOLUTION)), axis=1)
        E_R = lu.solve(-J.ravel()).reshape(shape)
        saved[f"E_R_delta_{d:g}"] = E_R[np.ix_(sx, sy)].astype(np.complex64)
        I_coh = np.abs(E_L + E_R) ** 2
        cross = 2 * np.real(E_L * np.conj(E_R))
        if vmax is None:
            vmax = np.percentile(I_coh[np.ix_(sx, sy)], 99)
            cmax = np.percentile(np.abs(cross[np.ix_(sx, sy)]), 99)
        for row, (field, cmap, lo, hi, name) in enumerate([
                (I_coh, "magma", 0, vmax, r"$|E_L+E_R|^2$"),
                (cross, "bwr", -cmax, cmax, r"$2\,\mathrm{Re}(E_L E_R^*)$")]):
            ax = axes[row, col]
            ax.pcolormesh(x[sx], y[sy], field[np.ix_(sx, sy)].T, cmap=cmap,
                          vmin=lo, vmax=hi, shading="gouraud", rasterized=True)
            ax.axvline(0, color="k" if row else "w", lw=0.6, ls=":")
            ax.plot(0, y_c, "+", color="lime", ms=12, mew=2)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
            ax.set_title(rf"{name}, $\delta={d:g}\lambda$", fontsize=12)
    np.savez_compressed(os.path.join(OUTPUT_DIR, "path_change_fields.npz"),
                        x=x[sx], y=y[sy],
                        E_L=E_L[np.ix_(sx, sy)].astype(np.complex64), **saved)
    fig.suptitle(rf"Right source moved up its channel by $\delta$, "
                 rf"$\hat b_\infty=5.4$, $\lambda={WAVELENGTH:g}\,\mu m$, "
                 rf"$\Delta x=\lambda/{RESOLUTION}$ (common colour scales; "
                 "dotted: symmetry axis; +: geodesic crossing)", fontsize=13)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "path_change_maps.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    path_maps()
    impact_maps()
