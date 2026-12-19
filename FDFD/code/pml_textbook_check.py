"""Does the PML form change the results of the paper?

fdfd.FDFD2D applies the PML stretch factor once, d/dx (1/s dE/dx); the
textbook stretched-coordinate PML (fdfd_textbook_pml.FDFD2DTextbook) applies
it twice. This script reruns the reference cases with the textbook PML, into
a separate results folder, and compares them with the saved runs of the
current solver, with the same analysis:

  1. two-beam fringe spacing, extremal RN, b_inf = 5.4, lambda = 1 um
     (two_beam_convergence.py), at lambda/10 and lambda/25;
  2. light reaching the square below the black hole, lambda = 0.6 um, PML of
     1.2 lambda (resolution_convergence_test.py): I_sq/I_inc and the
     two-wave (checkerboard) fraction, 21 annuli and continuous profile;
  3. full-domain intensity on a log scale, 21 annuli, lambda = 0.6 um,
     lambda/10 (the checkerboard case), against fdfd_profile_test.

Nothing of the existing results is overwritten.

Usage:
    python pml_textbook_check.py --solve    # run the missing simulations
    python pml_textbook_check.py            # compare saved runs
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

# Imported first: they put General/ and the ray-tracing code on sys.path.
import two_beam_convergence as C
import resolution_convergence_test as R
import profile_smoothness_test as P
import fringe_measure as F
import two_beam_interference as T
from cases import kn_auto_P_min
from fdfd_textbook_pml import FDFD2DTextbook
from plots_fdfd import M, P0
from reEz_wavelength_sweep import A, B_INF, MIN_DOMAIN, RHO_Q, SQUARE


OUTPUT_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "fdfd_textbook_pml_check"))
TWO_BEAM_RES = (10, 15, 20, 25)
SQUARE_RES = (10, 15, 20, 25)
SQUARE_LAMBDA = 0.6
CURRENT = {"two_beam": C.OUTPUT_DIR, "square": R.OUTPUT_DIR}
TEXTBOOK = {"two_beam": os.path.join(OUTPUT_DIR, "two_beam"),
            "square": os.path.join(OUTPUT_DIR, "square")}
FULL_CURRENT = os.path.join(P.OUTPUT_DIR, "run_21_lambda_0.6um.npz")
FULL_TEXTBOOK = os.path.join(OUTPUT_DIR, "full_21_lambda_0.6um_res10.npz")


def _use(form):
    # Point the two reference scripts at one solver and one results folder.
    C.OUTPUT_DIR, R.OUTPUT_DIR = CURRENT["two_beam"], CURRENT["square"]
    if form == "textbook":
        C.FDFD2D = R.FDFD2D = FDFD2DTextbook
        C.OUTPUT_DIR, R.OUTPUT_DIR = TEXTBOOK["two_beam"], TEXTBOOK["square"]


def solve():
    _use("textbook")
    for d in TEXTBOOK.values():
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(FULL_TEXTBOOK):
        lam = SQUARE_LAMBDA
        fdfd = FDFD2DTextbook(max(60 * lam, MIN_DOMAIN), max(60 * lam, MIN_DOMAIN),
                              lam / 10, lam, 12)
        P._set_profile(fdfd, "21", kn_auto_P_min(A, RHO_Q, B_INF))
        fdfd.set_gaussian_beam_source(B_INF * M, lam / 2, P0 * M)
        fdfd.solve()
        np.savez_compressed(FULL_TEXTBOOK, x=fdfd.x, y=fdfd.y,
                            E_z=fdfd.E_z.astype(np.complex64))
    R.solve_all(SQUARE_LAMBDA, SQUARE_RES, None)
    for res in TWO_BEAM_RES:
        if not os.path.exists(C._run_path(res)):
            C.solve(res)


def _two_beam(form, res):
    _use(form)
    d = np.load(C._run_path(res))
    E_L, E_R = d["E_L"].astype(complex), d["E_R"].astype(complex)
    return d["x"], d["y"], E_L, E_R


def _square(form, profile, res):
    _use(form)
    d = np.load(R._run_path(profile, SQUARE_LAMBDA, res, None))
    x, y, E = d["x"], d["y"], d["E_z"].astype(complex)
    I = np.abs(E) ** 2 / P._incident_intensity(x, y, E)
    sq = P._mask(x, y, SQUARE)
    return x, y, E, I, I[sq].mean(), P.two_wave_fraction(x, y, E, SQUARE_LAMBDA)


def compare():
    lines = ["PML check: current solver (1/s once) vs textbook PML (1/s twice)", ""]
    lines.append("1. Two-beam fringe spacing, b_inf = 5.4, lambda = 1 um [um]")
    lines.append(f"{'res':>5} {'current':>16} {'textbook':>16} {'change':>8} "
                 f"{'predicted':>10} {'field change':>13}")
    tb = {}
    for res in TWO_BEAM_RES:
        out = {}
        for form in ("current", "textbook"):
            x, y, E_L, E_R = _two_beam(form, res)
            out[form] = (x, y, E_L, E_R, F.report(x, y, E_L, E_R, B_INF, 1.0))
        (m0, u0, pred), (m1, u1, _) = out["current"][4], out["textbook"][4]
        c0 = 2 * np.real(out["current"][2] * np.conj(out["current"][3]))
        c1 = 2 * np.real(out["textbook"][2] * np.conj(out["textbook"][3]))
        dfield = np.linalg.norm(c1 - c0) / np.linalg.norm(c0)
        lines.append(f"{res:5g} {m0:9.4f} ± {u0:.4f} {m1:9.4f} ± {u1:.4f} "
                     f"{100 * (m1 / m0 - 1):+7.2f}% {pred:10.4f} {100 * dfield:12.2f}%")
        tb[res] = out
    lines += ["", f"2. Square below the black hole, lambda = {SQUARE_LAMBDA} um, PML 1.2 lambda",
              f"{'res':>5} {'profile':>10} {'I_sq/I_inc cur':>15} {'textbook':>10} "
              f"{'change':>8} {'two-wave cur':>13} {'textbook':>9}"]
    sq = {}
    for res in SQUARE_RES:
        for profile in R.PROFILES:
            a = _square("current", profile, res)
            b = _square("textbook", profile, res)
            lines.append(f"{res:5g} {profile:>10} {a[4]:15.2e} {b[4]:10.2e} "
                         f"{100 * (b[4] / a[4] - 1):+7.1f}% {a[5]:13.2f} {b[5]:9.2f}")
            sq[res, profile] = (a, b)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUTPUT_DIR, "pml_check_numbers.txt"), "w") as f:
        f.write(text + "\n")
    _plot_two_beam(tb)
    _plot_square(sq)
    _plot_full()


def _plot_two_beam(tb):
    res = max(TWO_BEAM_RES)
    x0, x1, y0, y1 = T.TOP_SQUARE
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor="white")
    crosses = []
    for form in ("current", "textbook"):
        x, y, E_L, E_R, _ = tb[res][form]
        crosses.append(2 * np.real(E_L * np.conj(E_R)))
    sx, sy = (x >= x0) & (x <= x1), (y >= y0) & (y <= y1)
    norm = (np.abs(E_L) ** 2 + np.abs(E_R) ** 2)[np.ix_(sx, sy)].max()
    for ax, c, title in zip(axes[:2], crosses, ("current PML", "textbook PML")):
        ax.pcolormesh(x[sx], y[sy], c[np.ix_(sx, sy)].T / norm, cmap="bwr",
                      vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        ax.set_title(rf"$2\,\mathrm{{Re}}(E_LE_R^*)$, {title}, $\lambda/{res}$")
    im = axes[2].pcolormesh(x[sx], y[sy], (crosses[1] - crosses[0])[np.ix_(sx, sy)].T / norm,
                            cmap="bwr", vmin=-0.05, vmax=0.05, shading="gouraud",
                            rasterized=True)
    axes[2].set_title("textbook − current (colour scale ±5%)")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes[:3]:
        ax.set_aspect("equal")
        ax.set_xlabel("μm")
        ax.set_ylabel("μm")
    y_c, _ = F.crossing(B_INF)
    iy = np.argmin(np.abs(y - y_c))
    line = np.abs(x) <= 4
    for c, lab, ls in zip(crosses, ("current", "textbook"), ("-", "--")):
        axes[3].plot(x[line], c[line, iy] / norm, ls, label=lab)
    axes[3].set_title("profile through the crossing point")
    axes[3].set_xlabel(r"$x$ [μm]")
    axes[3].legend()
    axes[3].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "two_beam_current_vs_textbook.png"),
                dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_square(sq):
    x0, x1, y0, y1 = SQUARE
    keys = [(10, "21"), (20, "continuous")]
    fig, axes = plt.subplots(len(keys), 2, figsize=(9, 4.2 * len(keys)),
                             facecolor="white", squeeze=False)
    for row, key in enumerate(keys):
        for col, (data, form) in enumerate(zip(sq[key], ("current", "textbook"))):
            x, y, E, I, Isq, frac = data
            E = E / np.sqrt(P._incident_intensity(x, y, E))
            sx, sy = (x >= x0) & (x <= x1), (y >= y0) & (y <= y1)
            im = axes[row, col].pcolormesh(x[sx], y[sy], E.real[np.ix_(sx, sy)].T,
                                           cmap="RdBu_r", vmin=-0.15, vmax=0.15,
                                           shading="gouraud", rasterized=True)
            label = "continuous" if key[1] == "continuous" else f"{key[1]} annuli"
            axes[row, col].set_title(
                f"{form} PML, {label}, λ/{key[0]}\n"
                f"I_sq/I_inc = {Isq:.2e}, two-wave = {frac:.2f}", fontsize=10)
            axes[row, col].set_aspect("equal")
    fig.colorbar(im, ax=axes, fraction=0.03, label=r"Re$(E_z)/\sqrt{I_\mathrm{inc}}$")
    fig.savefig(os.path.join(OUTPUT_DIR, "square_current_vs_textbook.png"),
                dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_full():
    fields = []
    for path in (FULL_CURRENT, FULL_TEXTBOOK):
        d = np.load(path)
        x, y, E = d["x"], d["y"], d["E_z"].astype(complex)
        fields.append(E / np.sqrt(P._incident_intensity(x, y, E)))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor="white")
    panels = (np.abs(fields[0]) ** 2, np.abs(fields[1]) ** 2,
              np.abs(fields[1] - fields[0]) ** 2)
    titles = ("current PML", "textbook PML", "|textbook − current|²")
    for ax, p, t in zip(axes, panels, titles):
        im = ax.pcolormesh(x, y, np.log10(p + 1e-12).T, cmap="inferno",
                           vmin=-6, vmax=0.5, shading="auto", rasterized=True)
        ax.set_title(f"log10 intensity / I_inc, {t}\n21 annuli, λ = 0.6 μm, λ/10")
        ax.set_aspect("equal")
        ax.set_xlabel("μm")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.savefig(os.path.join(OUTPUT_DIR, "full_log_current_vs_textbook.png"),
                dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve", action="store_true",
                        help="run the missing textbook-PML simulations first")
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if args.solve:
        solve()
    compare()


if __name__ == "__main__":
    main()
