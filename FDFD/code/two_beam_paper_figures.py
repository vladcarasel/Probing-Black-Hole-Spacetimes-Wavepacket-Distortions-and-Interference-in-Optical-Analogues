"""Paper figures for the two-beam tests, from the fields saved by
two_beam_maps.py (no new solve):
* forced_phase_maps.png: E_R multiplied by exp(i phi) after the solve, with the
  layout and colour scales of path_change_maps.png (phi = 2 pi delta/lambda);
* path_change_maps_paper.png: the Michelson maps without the title;
* impact_maps.png: for each b_inf, the incoherent sum over the full domain
  (beam paths, with the geodesics) and the coherent sum around the crossing;
* impact_spacing.png: spacing measured along the line through the crossing
  point, against the range predicted from the geodesics.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import two_beam_interference as T
from cases import kn_auto_P_min
from geodesics import kerr_newman_geodesic_xy
from plots_fdfd import M, P0, _geodesic_rotated_xy
from two_beam_tests import B_VALUES, OUTPUT_DIR

PHASES = (0, 0.5, 1.0, 1.5, 2.0)      # in units of pi
DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0)  # in units of lambda


def _geodesic(b):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b)
    _, _, rho, phi = kerr_newman_geodesic_xy(T.A, T.RHO_Q, b, T.ELL_SIGN, P0,
                                             p_min + 0.01)
    X, Y = _geodesic_rotated_xy(rho, phi, b, P0, M)
    i = np.where(np.diff(np.sign(X)) != 0)[0][0]
    y_c = Y[i] + X[i] / (X[i] - X[i + 1]) * (Y[i + 1] - Y[i])
    return X, Y, y_c


def _row_maps(axes, x, y, E_L, E_R_list, labels, y_c):
    I0 = np.abs(E_L + E_R_list[0]) ** 2
    C0 = 2 * np.real(E_L * np.conj(E_R_list[0]))
    vmax, cmax = np.percentile(I0, 99), np.percentile(np.abs(C0), 99)
    for col, (E_R, label) in enumerate(zip(E_R_list, labels)):
        for row, (field, cmap, lo, hi, name) in enumerate([
                (np.abs(E_L + E_R) ** 2, "magma", 0, vmax, r"$|E_L+E_R|^2$"),
                (2 * np.real(E_L * np.conj(E_R)), "bwr", -cmax, cmax,
                 r"$2\,\mathrm{Re}(E_L E_R^*)$")]):
            ax = axes[row, col]
            ax.pcolormesh(x, y, field.T, cmap=cmap, vmin=lo, vmax=hi,
                          shading="gouraud", rasterized=True)
            ax.axvline(0, color="k" if row else "w", lw=0.6, ls=":")
            ax.plot(0, y_c, "+", color="lime", ms=12, mew=2)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
            ax.set_title(f"{name}, {label}", fontsize=12)


def phase_and_path_maps():
    d = np.load(os.path.join(OUTPUT_DIR, "path_change_fields.npz"))
    x, y, E_L = d["x"], d["y"], d["E_L"].astype(complex)
    y_c = _geodesic(5.4)[2]
    E_R0 = d["E_R_delta_0"].astype(complex)
    for name, fields, labels in [
            ("forced_phase_maps.png",
             [np.exp(1j * p * np.pi) * E_R0 for p in PHASES],
             [rf"$\varphi={p:g}\pi$" for p in PHASES]),
            ("path_change_maps_paper.png",
             [d[f"E_R_delta_{dl:g}"].astype(complex) for dl in DELTAS],
             [rf"$\delta={dl:g}\lambda$" for dl in DELTAS])]:
        fig, axes = plt.subplots(2, 5, figsize=(21, 8.4), facecolor="white")
        _row_maps(axes, x, y, E_L, fields, labels, y_c)
        fig.tight_layout()
        out = os.path.join(OUTPUT_DIR, name)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {out}")


def impact_figures():
    rows = np.load(os.path.join(OUTPUT_DIR, "impact_parameter.npy"))
    fig, axes = plt.subplots(2, len(B_VALUES), figsize=(5.6 * len(B_VALUES), 11),
                             facecolor="white")
    measured = []
    for col, b in enumerate(B_VALUES):
        d = np.load(os.path.join(OUTPUT_DIR, f"fields_b{b:g}.npz"))
        x, y = d["x"], d["y"]
        E_L, E_R = d["E_L"].astype(complex), d["E_R"].astype(complex)
        X, Y, y_c = _geodesic(b)
        grid = type("Grid", (), {})()
        grid.x, grid.y, grid.dx = x, y, x[1] - x[0]
        measured.append(T.measured_spacing(
            grid, 2 * np.real(E_L * np.conj(E_R)), y_c))
        inc = np.abs(E_L) ** 2 + np.abs(E_R) ** 2
        coh = np.abs(E_L + E_R) ** 2
        for row, (field, region) in enumerate([
                (inc, (-15, 15, -15, 15)), (coh, (-5, 5, y_c - 5, y_c + 5))]):
            x0, x1, y0, y1 = region
            sx, sy = (x >= x0) & (x <= x1), (y >= y0) & (y <= y1)
            ax = axes[row, col]
            vmax = np.percentile(field[np.ix_(sx, sy)], 99.5 if row else 97)
            ax.pcolormesh(x[sx], y[sy], field[np.ix_(sx, sy)].T, cmap="magma",
                          vmin=0, vmax=vmax, shading="gouraud", rasterized=True)
            for s in (1, -1):
                ax.plot(s * X, Y, color="0.75", lw=1, ls="--")
            ax.plot(0, y_c, "+", color="lime", ms=12, mew=2)
            if row:
                ax.axhline(y_c, color="lime", lw=0.8)
            ax.add_patch(plt.Circle((0, 0), P0 * M, fill=False, color="0.6",
                                    lw=0.8))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xlabel("μm")
            ax.set_ylabel("μm")
            ax.set_title((r"$|E_L|^2+|E_R|^2$" if row == 0 else
                          r"$|E_L+E_R|^2$") + rf", $\hat b_\infty={b:g}$",
                         fontsize=13)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "impact_maps.png")
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")

    import fringe_measure as F
    res = []
    for bb in B_VALUES:
        d = np.load(os.path.join(OUTPUT_DIR, f"fields_b{bb:g}.npz"))
        res.append(F.report(d["x"], d["y"], d["E_L"].astype(complex),
                            d["E_R"].astype(complex), bb, 1.0))
    res = np.array(res)
    fig, ax = plt.subplots(figsize=(5.2, 4.0), facecolor="white")
    ax.errorbar(B_VALUES, res[:, 0], yerr=res[:, 1], fmt="o", color="C0",
                ms=6, capsize=3, zorder=2, label="FDFD")
    ax.plot(B_VALUES, res[:, 2], "x", color="C3", ms=10, mew=2.2, zorder=3,
            label="predicted from the geodesics")
    ax.set_xlim(min(B_VALUES) - 0.15, max(B_VALUES) + 0.15)
    ax.set_xticks(B_VALUES)
    ax.set_xlabel(r"$\hat b_\infty$")
    ax.set_ylabel(r"fringe spacing $\Lambda$ [μm]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "impact_spacing.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")
    for bb, (m, u, pr) in zip(B_VALUES, res):
        print(f"b = {bb}: measured {m:.4f} +- {u:.4f} um, predicted {pr:.4f} um "
              f"({100 * (m / pr - 1):+.1f}%)")


if __name__ == "__main__":
    phase_and_path_maps()
    impact_figures()
