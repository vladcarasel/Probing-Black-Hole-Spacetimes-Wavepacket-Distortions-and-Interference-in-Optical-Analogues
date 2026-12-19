"""All figures of the interference section (Sec. III) and Appendix C of the
paper, redrawn from saved results in one consistent style, with no titles
inside the images and text that stays readable at the printed size.

Each figure is drawn about 1.35 times wider than it is printed, so that the
fonts below appear at about 7-9 pt in the paper. Figures that are printed
across the full text width are drawn FULL inches wide; those printed at half
width, HALF inches wide.

Inputs (all produced by the analysis scripts, no new solve):
  results/fdfd_two_beam_res25/two_beam_fields.npz        two_beam_interference.py --resolution 25
  results/fdfd_two_beam_tests/path_change_fields.npz      two_beam_maps.py
  results/fdfd_two_beam_tests/path_change_results.npz     two_beam_tests.path_test
  results/fdfd_two_beam_tests/fields_b*.npz               two_beam_maps.py
  results/fdfd_two_beam_convergence/two_beam_res_*.npz    two_beam_convergence.py
  results/fdfd_two_beam_linearity/fields_lambda_*.npz     two_beam_linearity.py
  results/fdfd_ReEz_lambda_square/Ez_lambda_0.6um.npz     reEz_wavelength_sweep.py
  results/fdfd_resolution_test/run_*_lambda_0.6_*.npz     resolution_convergence_test.py
Output: results/paper_figures/*.png (the figures in Media/Interference/ of the paper).
"""

import os
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import two_beam_interference as T
import fringe_measure as F
from cases import kn_auto_P_min
from plots_fdfd import M, N_ANNULI_KN, P0, _add_annulus_edges
from ray_tracing_snell import build_kn_annuli
from two_beam_paper_figures import _geodesic

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
})
FULL, HALF = 9.0, 4.6
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.path.join(RES, "paper_figures")
B0 = T.B_INF


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def _edges(b):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b)
    return build_kn_annuli(T.A, T.RHO_Q, b, T.ELL_SIGN, p_min, P0,
                           N_ANNULI_KN)[0]


def _map(ax, x, y, field, region, cmap, lo, hi):
    x0, x1, y0, y1 = region
    sx, sy = (x >= x0) & (x <= x1), (y >= y0) & (y <= y1)
    im = ax.pcolormesh(x[sx], y[sy], field[np.ix_(sx, sy)].T, cmap=cmap,
                       vmin=lo, vmax=hi, shading="gouraud", rasterized=True)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    return im


# ---------------------------------------------------------------- Fig. 10
def two_beam_square():
    d = np.load(os.path.join(RES, "fdfd_two_beam_res25", "two_beam_fields.npz"))
    x, y, E_L, E_R = d["x"], d["y"], d["E_L"], d["E_R"]
    X, Y, y_c = _geodesic(B0)
    region = T.TOP_SQUARE
    inc = np.abs(E_L) ** 2 + np.abs(E_R) ** 2
    coh = np.abs(E_L + E_R) ** 2
    cross = 2 * np.real(E_L * np.conj(E_R))
    sx = (x >= region[0]) & (x <= region[1])
    sy = (y >= region[2]) & (y <= region[3])
    vmax = np.percentile(coh[np.ix_(sx, sy)], 99)
    cmax = np.percentile(np.abs(cross[np.ix_(sx, sy)]), 99)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 3.2), facecolor="white")
    for ax, field, cmap, lo, hi, title in [
            (axes[0], inc, "magma", 0, vmax, r"$|E_L|^2+|E_R|^2$"),
            (axes[1], coh, "magma", 0, vmax, r"$|E_L+E_R|^2$"),
            (axes[2], cross, "bwr", -cmax, cmax, r"$2\,\mathrm{Re}(E_L E_R^*)$")]:
        im = _map(ax, x, y, field, region, cmap, lo, hi)
        _add_annulus_edges(ax, _edges(B0), M)
        for s in (1, -1):
            ax.plot(s * X, Y, color="0.6", lw=0.8, ls="--")
        ax.plot(0, y_c, "+", color="lime", ms=9, mew=1.6)
        ax.set_xlim(region[0], region[1])
        ax.set_ylim(region[2], region[3])
        ax.set_title(title)
        ax.set_xlabel(r"$x$ [μm]")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"$y$ [μm]")
    for ax in axes[1:]:
        ax.axhline(y_c, color="lime", lw=0.9)

    # Inset: one fringe period between adjacent maxima along the line.
    iy = np.argmin(np.abs(y - y_c))
    prof = cross[:, iy]
    dx = x[1] - x[0]
    peaks = [i for i in range(1, len(x) - 1) if prof[i] > prof[i - 1]
             and prof[i] >= prof[i + 1] and abs(x[i]) < 1.5 and prof[i] > 0]
    def refine(i):
        a, b, c = prof[i - 1], prof[i], prof[i + 1]
        return x[i] + 0.5 * (a - c) / (a - 2 * b + c) * dx
    xs = sorted(refine(i) for i in peaks)
    i0 = int(np.argmin(np.abs(xs)))
    x_a, x_b = xs[i0], xs[i0 + 1]
    zx, zy = 1.0, 0.7
    ax = axes[2]
    ins = ax.inset_axes([0.63, 0.66, 0.35, 0.32])
    z0, z1 = y_c - 0.45, y_c + 0.95
    _map(ins, x, y, cross, (-zx, zx, z0, z1), "bwr", -cmax, cmax)
    ins.axhline(y_c, color="lime", lw=1)
    y_a = y_c + 0.35
    ins.annotate("", xy=(x_a, y_a), xytext=(x_b, y_a),
                 arrowprops=dict(arrowstyle="<->", color="k", lw=1.2,
                                 mutation_scale=7, shrinkA=0, shrinkB=0))
    for xv in (x_a, x_b):
        ins.plot([xv, xv], [y_c, y_a], color="k", lw=0.8)
    ins.text((x_a + x_b) / 2, y_a + 0.08, r"$\Lambda$", ha="center",
             va="bottom", fontsize=12)
    ins.set_xticks([])
    ins.set_yticks([])
    for side in ins.spines.values():
        side.set_linewidth(1)
    ax.add_patch(plt.Rectangle((-zx, z0), 2 * zx, z1 - z0, fill=False,
                               edgecolor="k", lw=1))
    fig.tight_layout()
    _save(fig, "two_beam_square.png")


# ---------------------------------------------------------------- Fig. 11
def _phase_rows(fig, axes, x, y, E_L, fields, labels, y_c, scales, names):
    vmax, cmax = scales
    for col, (E_R, label) in enumerate(zip(fields, labels)):
        for row, (field, cmap, lo, hi, name) in enumerate([
                (np.abs(E_L + E_R) ** 2, "magma", 0, vmax, names[0]),
                (2 * np.real(E_L * np.conj(E_R)), "bwr", -cmax, cmax,
                 names[1])]):
            ax = axes[row, col]
            ax.pcolormesh(x, y, field.T, cmap=cmap, vmin=lo, vmax=hi,
                          shading="gouraud", rasterized=True)
            ax.axvline(0, color="k" if row else "w", lw=0.5, ls=":")
            ax.plot(0, y_c, "+", color="lime", ms=8, mew=1.4)
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(name + "\n" + r"$y$ [μm]")
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel(r"$x$ [μm]")
            else:
                ax.set_xticklabels([])


def phase_maps():
    d = np.load(os.path.join(RES, "fdfd_two_beam_tests", "path_change_fields.npz"))
    x, y, E_L = d["x"], d["y"], d["E_L"].astype(complex)
    y_c = _geodesic(B0)[2]
    E0 = d["E_R_delta_0"].astype(complex)
    scales = (np.percentile(np.abs(E_L + E0) ** 2, 99),
              np.percentile(np.abs(2 * np.real(E_L * np.conj(E0))), 99))
    deltas = (0.0, 0.25, 0.5, 0.75, 1.0)
    for name, fields, labels, names in [
            ("forced_phase_maps.png",
             [np.exp(2j * np.pi * dl) * E0 for dl in deltas],
             [r"$\varphi=0$", r"$\varphi=\pi/2$", r"$\varphi=\pi$",
              r"$\varphi=3\pi/2$", r"$\varphi=2\pi$"],
             (r"$|E_L+e^{i\varphi}E_R|^2$",
              r"$2\,\mathrm{Re}(E_L e^{-i\varphi} E_R^*)$")),
            ("path_change_maps.png",
             [d[f"E_R_delta_{dl:g}"].astype(complex) for dl in deltas],
             [r"$\delta=0$", r"$\delta=\lambda/4$", r"$\delta=\lambda/2$",
              r"$\delta=3\lambda/4$", r"$\delta=\lambda$"],
             (r"$|E_L+E_R|^2$", r"$2\,\mathrm{Re}(E_L E_R^*)$"))]:
        fig, axes = plt.subplots(2, 5, figsize=(FULL, 4.15), facecolor="white",
                                 gridspec_kw={"wspace": 0.06, "hspace": 0.08})
        _phase_rows(fig, axes, x, y, E_L, fields, labels, y_c, scales, names)
        _save(fig, name)


# ---------------------------------------------------------- Figs. 12, 13
def impact():
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 6.3), facecolor="white")
    res = []
    for col, b in enumerate((4.6, 5.0, 5.4)):
        d = np.load(os.path.join(RES, "fdfd_two_beam_tests", f"fields_b{b:g}.npz"))
        x, y = d["x"], d["y"]
        E_L, E_R = d["E_L"].astype(complex), d["E_R"].astype(complex)
        res.append(F.report(x, y, E_L, E_R, b, 1.0))
        X, Y, y_c = _geodesic(b)
        for row, (field, region) in enumerate([
                (np.abs(E_L) ** 2 + np.abs(E_R) ** 2, (-15, 15, -15, 15)),
                (np.abs(E_L + E_R) ** 2, (-5, 5, y_c - 5, y_c + 5))]):
            x0, x1, y0, y1 = region
            sx, sy = (x >= x0) & (x <= x1), (y >= y0) & (y <= y1)
            vmax = np.percentile(field[np.ix_(sx, sy)], 99.5 if row else 97)
            ax = axes[row, col]
            _map(ax, x, y, field, region, "magma", 0, vmax)
            for s in (1, -1):
                ax.plot(s * X, Y, color="0.75", lw=0.8, ls="--")
            ax.plot(0, y_c, "+", color="lime", ms=8, mew=1.4)
            if row:
                ax.axhline(y_c, color="lime", lw=0.8)
            ax.add_patch(plt.Circle((0, 0), P0 * M, fill=False, color="0.6",
                                    lw=0.7))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_xlabel(r"$x$ [μm]")
            if col == 0:
                ax.set_ylabel(r"$y$ [μm]")
            if row == 0:
                ax.set_title(rf"$\hat b_\infty={b:.1f}$")
    fig.tight_layout()
    _save(fig, "impact_maps.png")

    res = np.array(res)
    bs = (4.6, 5.0, 5.4)
    fig, ax = plt.subplots(figsize=(HALF, 3.3), facecolor="white")
    ax.errorbar(bs, res[:, 0], yerr=res[:, 1], fmt="o", color="C0", ms=5,
                capsize=3, zorder=2, label="FDFD")
    ax.plot(bs, res[:, 2], "x", color="C3", ms=9, mew=2, zorder=3,
            label="geodesic prediction")
    ax.set_xlim(4.45, 5.55)
    ax.set_xticks(bs)
    ax.set_xlabel(r"$\hat b_\infty$")
    ax.set_ylabel(r"fringe spacing $\Lambda$ [μm]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, "impact_spacing.png")


# ---------------------------------------------------------- Figs. 14, 15
def checkerboard():
    d = np.load(os.path.join(RES, "fdfd_ReEz_lambda_square", "Ez_lambda_0.6um.npz"))
    x, y, E = d["x"], d["y"], d["E_z"]
    X, Y, _ = _geodesic(B0)
    fig, ax = plt.subplots(figsize=(HALF, 4.1), facecolor="white")
    im = _map(ax, x, y, E.real / np.abs(E).max(), (-15, 15, -15, 15),
              "RdBu_r", -0.3, 0.3)
    ax.plot(X, Y, color="0.35", lw=1.6)
    p_min = kn_auto_P_min(T.A, T.RHO_Q, B0)
    r_h = (1 + np.sqrt(1 - T.A ** 2 - T.RHO_Q ** 2)) * M
    for R, color, ls in [(P0 * M, "0.4", "-"), (2 * M, "#0066aa", "-"),
                         (r_h, "#cc3366", "--"), (p_min * M, "0.4", ":")]:
        ax.add_patch(plt.Circle((0, 0), R, fill=False, color=color, ls=ls,
                                lw=1.1))
    ax.add_patch(plt.Rectangle((-5, -15), 10, 10, fill=False, color="k",
                               ls="--", lw=1.4))
    ax.set_xlabel(r"$x$ [μm]")
    ax.set_ylabel(r"$y$ [μm]")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$\mathrm{Re}(E_z)/\max|E_z|$")
    fig.tight_layout()
    _save(fig, "checkerboard_full.png")

    from profile_smoothness_test import _incident_intensity
    resolutions = (10, 15, 20, 25)
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 5.0), facecolor="white",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    for row, profile in enumerate(("21", "continuous")):
        for col, r in enumerate(resolutions):
            d = np.load(os.path.join(RES, "fdfd_resolution_test",
                                     f"run_{profile}_lambda_0.6_res_{r}_pml1.2lambda.npz"))
            x, y = d["x"], d["y"]
            E = d["E_z"].astype(complex)
            E = E / np.sqrt(_incident_intensity(x, y, E))
            ax = axes[row, col]
            im = _map(ax, x, y, E.real, (-5, 5, -15, -5), "RdBu_r", -0.15, 0.15)
            if row == 0:
                ax.set_title(rf"$\lambda/\Delta x={r}$")
            ax.set_xticks([-4, 0, 4])
            if col == 0:
                ax.set_ylabel((r"$N_\mathrm{ann}=21$" if profile == "21" else
                               r"continuous $n(\hat{r})$") + "\n" + r"$y$ [μm]")
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel(r"$x$ [μm]")
            else:
                ax.set_xticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label(r"$\mathrm{Re}(E_z)/\sqrt{I_\mathrm{inc}}$")
    _save(fig, "checkerboard_convergence.png")


# ------------------------------------------------- Appendix C: convergence
def convergence():
    X, Y, y_c = _geodesic(B0)
    resolutions = (10, 15, 20, 25)
    rows = []
    for r in resolutions:
        d = np.load(os.path.join(RES, "fdfd_two_beam_convergence",
                                 f"two_beam_res_{r}.npz"))
        x, y = d["x"], d["y"]
        E_L, E_R = d["E_L"].astype(complex), d["E_R"].astype(complex)
        x0, x1, y0, y1 = T.TOP_SQUARE
        sq = ((x[:, None] >= x0) & (x[:, None] <= x1)
              & (y[None, :] >= y0) & (y[None, :] <= y1))
        cross = 2 * np.real(E_L * np.conj(E_R))
        cross = cross / (np.abs(E_L) ** 2 + np.abs(E_R) ** 2)[sq].max()
        rows.append((r, x, y, cross, F.report(x, y, E_L, E_R, B0, 1.0)))
    fig = plt.figure(figsize=(FULL, 5.4), facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=(1, 0.75), hspace=0.45,
                          wspace=0.45)
    for col, (r, x, y, cross, _) in enumerate(rows):
        ax = fig.add_subplot(gs[0, col])
        _map(ax, x, y, cross, T.TOP_SQUARE, "bwr", -1, 1)
        for s in (1, -1):
            ax.plot(s * X, Y, color="0.4", lw=0.7, ls="--")
        ax.plot(0, y_c, "+", color="lime", ms=8, mew=1.4)
        ax.axhline(y_c, color="green", lw=0.7)
        ax.set_xlim(T.TOP_SQUARE[0], T.TOP_SQUARE[1])
        ax.set_ylim(T.TOP_SQUARE[2], T.TOP_SQUARE[3])
        ax.set_title(rf"$\lambda/\Delta x={r}$")
        ax.set_xlabel(r"$x$ [μm]")
        if col == 0:
            ax.set_ylabel(r"$y$ [μm]")
    bottom = gs[1, :].subgridspec(1, 2, width_ratios=(3, 1), wspace=0.32)
    ax = fig.add_subplot(bottom[0])
    for r, x, y, cross, _ in rows:
        iy = np.argmin(np.abs(y - y_c))
        line = np.abs(x) <= 4.0
        ax.plot(x[line], cross[line, iy], lw=1, label=rf"$\lambda/\Delta x={r}$")
    ax.set_xlabel(r"$x$ [μm] along the line through the crossing point")
    ax.set_ylabel("interference term\n(normalised)")
    ax.legend(ncol=4, fontsize=8.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(bottom[1])
    m = np.array([row[4] for row in rows])
    ax.errorbar(resolutions, m[:, 0], yerr=m[:, 1], fmt="o-", color="C0",
                ms=4, capsize=3, label="FDFD")
    ax.axhline(m[0, 2], color="C3", ls="--", label="prediction")
    ax.set_xticks(resolutions)
    ax.set_xlabel(r"$\lambda/\Delta x$")
    ax.set_ylabel(r"$\Lambda$ [μm]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "two_beam_convergence.png")


# ----------------------------------------------- Appendix C: path change
def path_graph():
    d = np.load(os.path.join(RES, "fdfd_two_beam_tests", "path_change_results.npz"))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(FULL, 3.0), facecolor="white",
                                   gridspec_kw={"width_ratios": (1.5, 1)})
    norm = np.abs(d["profiles"][0]).max()
    labels = {0.0: r"$\delta=0$", 0.5: r"$\delta=\lambda/2$", 1.0: r"$\delta=\lambda$"}
    for dl, p in zip(d["profile_deltas"], d["profiles"]):
        ax0.plot(d["x"], p / norm, lw=1, label=labels[float(dl)])
    ax0.set_xlabel(r"$x$ [μm] along the line through the crossing point")
    ax0.set_ylabel("interference term\n(normalised)")
    ax0.legend(ncol=3, fontsize=8.5, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax0.grid(alpha=0.3)
    ax1.plot(d["deltas"], d["deltas"], "--", color="C3", label=r"$\delta/\lambda$")
    ax1.plot(d["deltas"], d["shift"], "o", color="C0", ms=4, label="FDFD")
    ax1.set_xlabel(r"source displacement $\delta/\lambda$")
    ax1.set_ylabel("fringe shift [fringes]")
    ax1.legend()
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "path_change.png")


# ---------------------------------------- Appendix C: wavelength dependence
def linearity():
    lams = (0.6, 0.8, 1.0, 1.3, 1.6)
    rows = []
    for lam in lams:
        d = np.load(os.path.join(RES, "fdfd_two_beam_linearity",
                                 f"fields_lambda_{lam:g}um.npz"))
        rows.append(F.report(d["x"], d["y"], d["E_L"].astype(complex),
                             d["E_R"].astype(complex), B0, lam))
    rows = np.array(rows)
    slope = F.predicted(B0, 1.0)
    fig, ax = plt.subplots(figsize=(HALF, 3.3), facecolor="white")
    lam_line = np.linspace(0, 1.75, 50)
    ax.plot(lam_line, slope * lam_line, "--", color="C3", label="prediction")
    ax.errorbar(lams, rows[:, 0], yerr=rows[:, 1], fmt="o", color="C0", ms=5,
                capsize=3, label="FDFD")
    ax.set_xlim(0, 1.75)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$\lambda$ [μm]")
    ax.set_ylabel(r"fringe spacing $\Lambda$ [μm]")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "two_beam_linearity.png")


if __name__ == "__main__":
    import sys
    jobs = {"square": two_beam_square, "phase": phase_maps, "impact": impact,
            "checker": checkerboard, "conv": convergence, "path": path_graph,
            "lin": linearity}
    for name in (sys.argv[1:] or jobs):
        jobs[name]()
