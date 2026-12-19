#!/usr/bin/env python3
"""
The SAME physical wavepacket shot into two black holes of very different size, through the same 'region'.

Setup (as agreed)
    * the packet is identical in both: same physical length/width [um] and same spectrum;
    * it is shot through the same region of the mapping: same b/R_S and same start/R_S, so in units of R_S the
      central trajectory is identical (the index / metric it explores is the same function of r/R_S);
    * only the SIZE of the hole differs:  a real (large) black hole for GR, the 5 um optical black hole for n(r).

What then differs is the gradient per size of the packet: the packet samples the metric (or the index) over its
own extent, and the relative variation across it is  ~ |grad ln n| * sigma  ~  sigma / R_S.
For a real hole this is ~1e-9, for the optical hole ~0.3, so the deformation is negligible in one case and large in
the other. This script prints that hierarchy explicitly, shows the packet at the same points of the trajectory in
both holes (physical units), and sweeps the hole size at fixed packet.

Physics: exactly that of the 3-D programs (gr_wavepacket_3d.py, optical_wavepacket_3d.py) (through compare_gr_optical.py), so the numbers match their figures.
Optical: a device of radius EDGE_OVER_RS in vacuum, the packet created at the start radius (in vacuum) and dispersing
from the flat entrance face.  GR: the packet created at the start radius, its spectrum measured there (EMIT_AT_START).
Both default to the settings of the 3-D programs.  Every run lasts until the central ray is back at the start radius.

Figures (white, drawn at their printed size, PNG + PDF; the text that used to be the titles is written to
same_packet_captions.txt): same_packet_two_black_holes (the packet at the same points of the path in the three cases)
and same_packet_size_sweep (deformation vs hole size at fixed packet).  --gif: an animation (white as well).

Needs gr_wavepacket_3d.py, optical_wavepacket_3d.py, compare_gr_optical.py, wave_packet_2D.py and
the repository modules.
    python same_packet_two_black_holes.py
    python same_packet_two_black_holes.py --real-bh-size 1.5e10 --packet-length 2 --packet-width 1
    python same_packet_two_black_holes.py --edge-over-rs none --no-emit-at-start     # the old models
"""

import argparse
import contextlib
import io
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import gr_wavepacket_3d as g
import optical_wavepacket_3d as o
from optical_wavepacket_3d import fmt_len
from compare_gr_optical import (analogue_check, gr_config, run_gr_passage, opt_config, run_opt_passage,
                                    EDGE_OVER_RS, EMIT_AT_START)

# =============================================================================
# PARAMETERS  (all can also be overridden from the command line, see --help)
# =============================================================================
# Dispersion of the optical medium:  n = n_base(r) * (A + B / lambda^2),  lambda in nm, B in nm^2
CAUCHY_A = 1.5             # same value as wave_packet_2D.py
CAUCHY_B = 5000             # same value as wave_packet_2D.py  [nm^2]

# The two black holes
REAL_BH_SIZE_UM = 1.5e9    # M of the real black hole [um]   (1.5e9 um = 1.5 km, R_S = 3 km)
OPT_BH_SIZE_UM = 2.5      # M of the optical black hole [um] (R_S = 5 um, the repository's optical BH)

# The 'region' both are shot through (ratios to R_S = 2M -> identical central trajectory)
B_OVER_RS = 8.0            # impact parameter / R_S
START_OVER_RS = 30.0       # start radius / R_S

# The packet: identical PHYSICAL packet in both black holes
PACKET_LENGTH_UM = 3.75    # rms length along the motion [um]
PACKET_WIDTH_UM = 1.5      # rms width across the motion [um]
LAMBDA0_NM = 550.0         # central wavelength [nm]
LAMBDA_SIGMA_NM = 100.0    # spectral rms width [nm]

N_PHOTONS = 3000           # rays per run
SEED = 7
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "same_packet_two_black_holes")
# The model is that of the 3-D programs: EDGE_OVER_RS (optical device radius / R_S, vacuum outside; None = old unbounded
# medium) and EMIT_AT_START (GR spectrum measured at the start point) are imported from them (command line:
# --edge-over-rs, --emit-at-start / --no-emit-at-start).

# ---- FIGURES (white, drawn at their printed size, PNG + PDF + caption text) ----
PAPER_FIG_WIDTH_IN = 7.0   # full text width [in]: 7.0 for two-column journals, ~6.3 for A4 one-column
PAPER_FONT_PT = 9.0        # text size at the printed size [pt]
CASE_COLOURS = ("#1f77b4", "#2ca02c", "#d62728")    # GR, optical B = 0, optical B


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def gr_case(M, a, n, frames=61):
    cfg = gr_config(M, a.b_over_rs, a.start_over_rs, a.packet_length, a.packet_width, n, a.lam0, a.lam_sigma, False,
                    a.seed, a.emit_at_start, frames)
    res, st = run_gr_passage(cfg)
    return cfg, res, st


def opt_case(M, a, n, B, frames=61):
    cfg, obh = opt_config(M, a.b_over_rs, a.start_over_rs, a.packet_length, a.packet_width, n, a.lam0, a.lam_sigma,
                          a.A, B, False, a.seed, 3.0, a.edge_over_rs, frames)
    res, st = run_opt_passage(cfg, obh)
    return cfg, res, st, obh


def frame_coords(res, st, j):
    """Photon coordinates relative to the central photon: along the motion, across (in plane), out of plane [M]."""
    pc = res["pos"][:, 0, :].astype(float)
    a = st["active"][j]
    P = res["pos"][j][a].astype(float) - pc[j]
    e_par, e_1, e_2 = g.packet_axes(pc[j], st["vdir"][j])
    return P @ e_par, P @ e_1, P @ e_2, a


def summary(res, st, frac_key):
    x0 = frame_coords(res, st, 0)
    x1 = frame_coords(res, st, -1)
    return dict(par0=x0[0].std(), par1=x1[0].std(), in0=x0[1].std(), in1=x1[1].std(), out0=x0[2].std(),
                out1=x1[2].std(), absorbed=float(st[frac_key][-1]),
                lag=float(st["chirp"][-1]) if "chirp" in st else np.nan)


def snapshot_frames(res, fracs):
    """Frames at given fractions of the central-photon arclength (same points of the trajectory in every case)."""
    pc = res["pos"][:, 0, :].astype(float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pc, axis=0), axis=1))])
    s /= s[-1]
    return [int(np.argmin(np.abs(s - f))) for f in fracs]


def _paper_rc():
    F = float(PAPER_FONT_PT)
    return {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
            "font.size": F, "axes.labelsize": F, "axes.titlesize": F, "xtick.labelsize": F - 1,
            "ytick.labelsize": F - 1, "legend.fontsize": F - 1.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
            "lines.markersize": 3.5, "axes.labelpad": 2.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
            "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "ps.fonttype": 42}


def _save(fig, out, dpi=400):
    """PNG and PDF (text and lines as vectors, point clouds rasterised) at the figure's printed size."""
    base = os.path.splitext(out)[0]
    fig.savefig(base + ".png", dpi=dpi)
    fig.savefig(base + ".pdf", dpi=dpi)
    plt.close(fig)
    print("Saved", base + ".png", "and", base + ".pdf")
    return [base + ".png", base + ".pdf"]


def _halo(txt, w=2.0):
    from matplotlib import patheffects
    txt.set_path_effects([patheffects.withStroke(linewidth=w, foreground="white")])
    return txt


def _case_label(name, M):
    return f"{name}   ($R_S$ = {fmt_len(2 * M)})"


ANISO_BOX_ABOVE = 4.0     # panels of figure 1 get separate along/across ranges when the launched packet is this
                          # elongated (length/width or width/length); 3.75 x 1.5 um (2.5) keeps square boxes


def colour_window_of(a):
    """Stretched-colour window of the 3-D programs for this packet's spectrum (None: true colours)."""
    return o.colour_window(dict(lam0=a.lam0, lam_sigma=a.lam_sigma, colour_stretch=a.colour_stretch))


def figure_same_packet(cases, a, out):
    """The packet in its own frame (along the motion x across it in the orbital plane, micrometres) at the same
    fractions of the path in the three cases; one common scale per column."""
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    F = float(PAPER_FONT_PT)
    K = len(a.fractions)
    W = float(PAPER_FIG_WIDTH_IN)
    left, right, gap = 0.06, 0.06, 0.06
    pw = (W - left - right - (K - 1) * gap) / K
    col_h, row_h, foot_h = 0.56, 0.24, 0.66
    H = col_h + 3 * (row_h + pw) + foot_h
    frs = [snapshot_frames(res, a.fractions) for (_, _, res, _, _, _) in cases]
    win = colour_window_of(a)
    pc_ref = cases[0][2]["pos"][:, 0, :].astype(float)                 # the GR path (same in units of R_S)
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        for col in range(K):
            ext = ex_par = ex_in = 0.0
            for (name, cfg, res, st, fk, M), fr in zip(cases, frs):
                x = frame_coords(res, st, fr[col])
                if len(x[0]) > 5:
                    ext = max(ext, 1.15 * np.percentile(np.hypot(x[0], x[1]), 98) * M)
                    ex_par = max(ex_par, 1.15 * np.percentile(np.abs(x[0]), 98) * M)
                    ex_in = max(ex_in, 1.15 * np.percentile(np.abs(x[1]), 98) * M)
            ext = max(ext, 1.2 * max(a.packet_length, a.packet_width) * 2.2)
            # a strongly elongated packet (e.g. 30 um long but mm wide) would be a thin line in a square box: then the
            # two axes get their own range (the box is no longer to scale; both half-widths are printed)
            ex_par = max(ex_par, 1.2 * a.packet_length * 2.2)
            ex_in = max(ex_in, 1.2 * a.packet_width * 2.2)
            aniso = (max(a.packet_length, a.packet_width) / min(a.packet_length, a.packet_width)
                     > ANISO_BOX_ABOVE)                                  # set by the launched packet only
            x0 = left + col * (pw + gap)
            xc = (x0 + 0.5 * pw) / W
            r_rs = np.linalg.norm(pc_ref[frs[0][col]]) / 2.0
            fig.text(xc, 1 - 0.04 / H, f"{100 * a.fractions[col]:.0f} % of the path", ha="center", va="top",
                     fontsize=F - 0.5, fontweight="bold")
            fig.text(xc, 1 - (0.04 + 0.17) / H, rf"$r = {r_rs:.1f}\,R_S$", ha="center", va="top", fontsize=F - 1)
            box_txt = (r"box $\pm$" + fmt_len(ex_par) + r" $\times$ $\pm$" + fmt_len(ex_in) if aniso
                       else r"box $\pm$" + fmt_len(ext))
            fig.text(xc, 1 - (0.04 + 0.33) / H, box_txt, ha="center", va="top", fontsize=F - 1.5 - (1 if aniso else 0),
                     color="0.3")
            for row, ((name, cfg, res, st, fk, M), fr) in enumerate(zip(cases, frs)):
                y0 = H - col_h - (row + 1) * (row_h + pw)
                if col == 0:
                    fig.text(left / W, (y0 + pw + 0.05) / H, _case_label(name, M), ha="left", va="bottom",
                             fontsize=F - 0.5, color=CASE_COLOURS[row], fontweight="bold")
                ax = fig.add_axes([x0 / W, y0 / H, pw / W, pw / H])
                j = fr[col]
                xp, x1, x2, act = frame_coords(res, st, j)
                if win is not None:          # stretched colours: every row by the emitted / vacuum wavelength
                    cols = o.display_rgb(res["lam"][act], win)
                else:
                    cols = g.cloud_colours(res, cfg, j)[act] if row == 0 else o.wavelength_to_rgb(res["lam"][act])
                ax.scatter(xp * M, x1 * M, c=cols, s=0.6, alpha=0.75, linewidths=0, rasterized=True)
                ax.add_patch(Ellipse((0, 0), 4 * a.packet_length, 4 * a.packet_width, fill=False, ec="black", ls=":",
                                     lw=0.6))
                if aniso:
                    ax.set_xlim(-ex_par, ex_par); ax.set_ylim(-ex_in, ex_in); ax.set_aspect("auto")
                else:
                    ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext); ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.5); sp.set_color("0.55")
                sx, sy = (xp.std() * M, x1.std() * M) if len(xp) > 3 else (0.0, 0.0)
                _halo(ax.text(0.04, 0.04, rf"$\sigma_L$ {fmt_len(sx)}" + "\n" + rf"$\sigma_W$ {fmt_len(sy)}",
                              transform=ax.transAxes, fontsize=F - 2.5, va="bottom", ha="left", linespacing=1.15))
                absd = 100 * float(st[fk][j])
                if absd >= 0.5:
                    _halo(ax.text(0.96, 0.96, f"absorbed {absd:.0f} %", transform=ax.transAxes, fontsize=F - 2.5,
                                  va="top", ha="right", color="0.25"))
        # footer: how to read the panels + the colour scale
        aniso_any = (max(a.packet_length, a.packet_width) / min(a.packet_length, a.packet_width) > ANISO_BOX_ABOVE)
        fig.text(left / W, 0.40 / H, "horizontal: along the motion;  vertical: across it, in the orbital plane",
                 fontsize=F - 1.5, ha="left", va="bottom")
        if aniso_any:
            fig.text(left / W, 0.02 / H, "axes not to scale: each column's box is $\\pm$(along) $\\times$ $\\pm$(across)",
                     fontsize=F - 1.5, ha="left", va="bottom")
        fig.text(left / W, 0.20 / H, "dotted: the initial packet (2$\\sigma$);  colour: wavelength "
                 + ("(GR: measured locally)" if win is None else "(GR: as emitted), stretched over the spectrum"),
                 fontsize=F - 1.5, ha="left", va="bottom")
        if win is not None:
            cax = fig.add_axes([0.60, 0.36 / H, 0.36, 0.13 / H])
            o._p_wl_colorbar_stretched(fig, cax, win, r"wavelength $\lambda$ (nm)", "horizontal")
            return _save(fig, out)
        cax = fig.add_axes([0.60, 0.36 / H, 0.36, 0.07 / H])
        wl = np.linspace(380, 750, 256)
        cb = fig.colorbar(ScalarMappable(norm=Normalize(380, 750), cmap=ListedColormap(o.wavelength_to_rgb(wl))),
                          cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=F - 2, width=0.5, length=2, pad=1)
        cb.set_label(r"wavelength $\lambda$ (nm)", fontsize=F - 1.5, labelpad=1)
        return _save(fig, out)


def figure_size_sweep(sw, dadb_gr, dadb_op, a, out):
    """Deformation against the size of the hole, packet fixed: (a) length, (b) in-plane width, (c) gradient per packet
    size, (d) dispersive lag."""
    F = float(PAPER_FONT_PT)
    W, H = float(PAPER_FIG_WIDTH_IN), 4.7
    cG, c0, c1 = CASE_COLOURS
    RS = np.array([r[0] for r in sw])
    sw_o = [r for r in sw if r[3] is not None]
    RSo = np.array([r[0] for r in sw_o])
    with plt.rc_context(_paper_rc()):
        fig = plt.figure(figsize=(W, H))
        left, right, gx, bot, top, gy = 0.62, 0.10, 0.80, 0.42, 0.26, 0.66
        pw, ph = (W - left - right - gx) / 2, (H - bot - top - gy) / 2
        ax = [fig.add_axes([(left + c * (pw + gx)) / W, (bot + (1 - r) * (ph + gy)) / H, pw / W, ph / H])
              for r in range(2) for c in range(2)]
        lab = ["GR", r"optical, $B = 0$", rf"optical, $B = {a.B:g}$ nm$^2$"]
        for k, key in enumerate(("par", "in")):
            A_ = ax[k]
            A_.plot(RS, [r[2][key + "1"] / r[2][key + "0"] for r in sw], "o-", color=cG, label=lab[0])
            A_.plot(RSo, [r[3][key + "1"] / r[3][key + "0"] for r in sw_o], "s--", color=c0, label=lab[1])
            A_.plot(RSo, [r[4][key + "1"] / r[4][key + "0"] for r in sw_o], "^-", color=c1, label=lab[2])
            A_.axhline(1, color="k", lw=0.5)
            A_.set_ylabel([r"length $\sigma_L$", r"width $\sigma_W$ (in plane)"][k] + "\n(final / initial)")
        ax[2].plot(RS, [r[1] for r in sw], "o-", color="k", label=r"packet width / $R_S$")
        ax[2].plot(RS, [dadb_gr * a.packet_width / (x / 2) for x in RS], "o-", color=cG,
                   label="GR: differential deflection (rad)")
        ax[2].plot(RS, [dadb_op * a.packet_width / (x / 2) for x in RS], "s--", color=c0,
                   label="analogue: differential deflection (rad)")
        ax[2].set_ylabel("size ratio, angle (rad)")
        ax[3].plot(RSo, [(r[4]["lag"] - r[3]["lag"]) * (r[0] / 2) for r in sw_o], "o-", color=c1,
                   label=r"red$-$blue lag ($\mu$m)")
        ax[3].plot(RSo, RSo, "--", color="0.5", lw=0.8, label=r"$= R_S$")
        ax[3].set_ylabel(r"dispersive lag ($\mu$m)")
        from matplotlib.ticker import LogLocator
        for k, A_ in enumerate(ax):
            A_.set_xscale("log")
            A_.set_yscale("linear" if k == 1 else "log")
            if k == 0:              # (a): a narrow range (all ratios ~1) is clearer, and labelled sanely, linearly
                yv = np.array([ln.get_ydata() for ln in A_.get_lines()[:3]], dtype=object)
                yv = np.concatenate([np.asarray(v, float) for v in yv])
                yv = yv[np.isfinite(yv) & (yv > 0)]
                if yv.size and yv.max() / yv.min() < 3.0:
                    A_.set_yscale("linear")
                    A_.set_ylabel(r"length $\sigma_L$ (final / initial)", labelpad=2)   # one line: wider ticks
            A_.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
            A_.grid(alpha=0.25, lw=0.4, which="major")
            A_.set_xlabel(r"black-hole size $R_S$ ($\mu$m)")
            A_.legend(loc="center right" if k == 1 else "best", frameon=False, handlelength=1.6, borderaxespad=0.3,
                      labelspacing=0.3)
            p_ = A_.get_position()
            fig.text(p_.x0 - 0.56 / W, p_.y1 + 0.06 / H, f"({'abcd'[k]})", fontweight="bold", ha="left", va="bottom")
        ymax = max([r[2]["in1"] / r[2]["in0"] for r in sw] + [r[k_]["in1"] / r[k_]["in0"] for r in sw_o for k_ in (3, 4)])
        ax[1].set_ylim(0, 1.25 * ymax)
        return _save(fig, out)


def write_captions(a, cases, path):
    E = a.edge_over_rs
    model = ((f"Optical analogue: a device of radius {E:g} R_S in vacuum (n = 1, no dispersion outside); the packet is "
              f"created at t = 0 at the start radius, in vacuum, and disperses from the flat entrance face of the device. "
              if E is not None else "Optical analogue: unbounded dispersive medium. ")
             + f"GR: the packet is created at t = 0 at the start radius, its spectrum measured "
             + ("there" if a.emit_at_start else "at infinity") + ". ")
    setup = (f"Packet {fmt_len(a.packet_length)} x {fmt_len(a.packet_width)} (rms length x width), {a.lam0:g} +- "
             f"{a.lam_sigma:g} nm; b = {a.b_over_rs:g} R_S, start {a.start_over_rs:g} R_S; real hole R_S = "
             f"{fmt_len(2 * cases[0][5])}, optical hole R_S = {fmt_len(2 * cases[1][5])}; Cauchy A = {a.A:g}, "
             f"B = {a.B:g} nm^2. ")
    text = {
        "two_black_holes": "The same physical wavepacket at the same points of the same region of the mapping (same "
                           "b/R_S and start/R_S) in a real black hole (GR) and in the optical one (without and with "
                           "material dispersion). Each panel shows the ray cloud in the packet's own frame (horizontal: "
                           "along the motion; vertical: across it, in the orbital plane), one common scale per column "
                           "(box half-width given on top); dotted: the initial packet (2 sigma); sigma_L, sigma_W: "
                           "rms sizes. Colour: wavelength (GR: measured by a static observer at the photon). "
                           + model + setup,
        "size_sweep": "The same packet in black holes of increasing size (same b/R_S): (a) final/initial rms length "
                      "along the motion and (b) width across it in the orbital plane, for GR and the optical analogue "
                      "without/with dispersion (optical only up to R_S = 0.2 m); (c) packet width / R_S and the "
                      "differential deflection across the packet (GR geodesics and the analogue rays), both falling as "
                      "1/R_S; (d) the dispersive red-blue lag of the optical hole, growing with the size of the "
                      "medium, against R_S. " + model + setup,
    }
    with open(path, "w") as fh:
        for k, v in text.items():
            fh.write(f"[{k}]\n{v}\n\n")
    print("Saved", path)


def make_gif(cases, a, out, every=1, dpi=70):
    """
    Side-by-side animation of the same packet in the three cases, at the SAME point of the central path
    (equal fractions of the central-photon arclength). Top left: the trajectory in units of R_S (identical
    region for all); bottom: the packet in its own frame, in micrometres, on a common scale.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    K = len(cases[0][2]["times"])
    fracs = np.linspace(0, 1, K)[::max(1, every)]
    idx = [snapshot_frames(res, fracs) for (_, _, res, _, _, _) in cases]
    col = list(CASE_COLOURS)
    path = [res["pos"][:, 0, :].astype(float)[:, :2] / 2.0 for (_, _, res, _, _, _) in cases]     # in R_S

    ext = np.zeros(len(fracs))
    for k in range(len(fracs)):
        e = 0.0
        for c, (_, _, res, st, _, M) in enumerate(cases):
            xp, x1, _, _ = frame_coords(res, st, idx[c][k])
            if len(xp) > 5:
                e = max(e, 1.15 * np.percentile(np.hypot(xp, x1), 98) * M)
        ext[k] = max(e, 2.6 * max(a.packet_length, a.packet_width))
    ext = np.convolve(np.pad(ext, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")

    fig = plt.figure(figsize=(13.6, 8.8), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.30, wspace=0.20, left=0.06, right=0.98, top=0.89, bottom=0.07)
    axT = fig.add_subplot(gs[0, 0])
    axI = fig.add_subplot(gs[0, 1:])
    axP = [fig.add_subplot(gs[1, c]) for c in range(3)]
    ttl = fig.suptitle("", color="black", fontsize=11)
    Rlim = a.start_over_rs * 1.05

    def update(k):
        axT.cla(); axT.set_facecolor("white")
        axT.add_patch(plt.Circle((0, 0), 1.0, color="#111111", zorder=1))
        axT.add_patch(plt.Circle((0, 0), 1.5, fill=False, ec="#e07b00", lw=0.8, ls="--", zorder=2))
        if a.edge_over_rs is not None:                                 # optical device: vacuum outside
            axT.add_patch(plt.Circle((0, 0), a.edge_over_rs, fill=False, ec="0.5", lw=0.8, ls="--", zorder=1))
        for c in range(3):
            j = idx[c][k]
            axT.plot(path[c][: j + 1, 0], path[c][: j + 1, 1], color=col[c], lw=1.0, alpha=0.8)
            axT.scatter([path[c][j, 0]], [path[c][j, 1]], color=col[c], s=28, zorder=3)
        axT.set_xlim(-Rlim, Rlim); axT.set_ylim(-Rlim, Rlim); axT.set_aspect("equal")
        axT.tick_params(colors="black", labelsize=7)
        for sp in axT.spines.values():
            sp.set_color("#777777")
        axT.set_xlabel("x / R_S", color="black", fontsize=8); axT.set_ylabel("y / R_S", color="black", fontsize=8)
        axT.set_title("same region: central path in units of R_S", color="black", fontsize=9)

        axI.cla(); axI.set_facecolor("white"); axI.axis("off")
        lines = [f"path fraction {100 * fracs[k]:5.1f} %", ""]
        for c, (name, cfg, res, st, fk, M) in enumerate(cases):
            xp, x1, x2, act = frame_coords(res, st, idx[c][k])
            sx = fmt_len(xp.std() * M) if len(xp) > 3 else "-"
            s1 = fmt_len(x1.std() * M) if len(xp) > 3 else "-"
            s2 = fmt_len(x2.std() * M) if len(xp) > 3 else "-"
            lines.append(f"{name}  (R_S = {fmt_len(2 * M)}):")
            lines.append(f"     \u03c3_L / \u03c3_W / \u03c3_H = {sx} / {s1} / {s2};   "
                         f"absorbed {100 * float(st[fk][idx[c][k]]):.0f} %")
        lines += ["", f"packet at start: {fmt_len(a.packet_length)} \u00d7 {fmt_len(a.packet_width)}   "
                  f"(width/R_S = {a.packet_width / (2 * cases[0][5]):.1e} real,  {a.packet_width / (2 * cases[1][5]):.2g} optical)"]
        for i_, ln in enumerate(lines):
            axI.text(0.0, 1.0 - 0.085 * i_, ln, color=col[(i_ - 2) // 2] if 2 <= i_ < 8 and i_ % 2 == 0 else "black",
                     fontsize=9, family="monospace", transform=axI.transAxes, va="top")

        for c, (name, cfg, res, st, fk, M) in enumerate(cases):
            A_ = axP[c]
            A_.cla(); A_.set_facecolor("white")
            j = idx[c][k]
            xp, x1, x2, act = frame_coords(res, st, j)
            win = colour_window_of(a)
            if win is not None:
                cols = o.display_rgb(res["lam"][act], win)
            else:
                cols = g.cloud_colours(res, cfg, j)[act] if c == 0 else o.wavelength_to_rgb(res["lam"][act])
            A_.scatter(xp * M, x1 * M, c=cols, s=2.5, alpha=0.75, rasterized=True)
            A_.add_patch(Ellipse((0, 0), 4 * a.packet_length, 4 * a.packet_width, fill=False, ec="black", ls=":", lw=0.8))
            A_.set_xlim(-ext[k], ext[k]); A_.set_ylim(-ext[k], ext[k]); A_.set_aspect("equal")
            A_.tick_params(colors="#444444", labelsize=7)
            for sp in A_.spines.values():
                sp.set_color(col[c])
            A_.set_title(name, color=col[c], fontsize=9)
            A_.set_xlabel("along the motion  [\u00b5m]", color="black", fontsize=8)
            if c == 0:
                A_.set_ylabel("across (in plane)  [\u00b5m]", color="black", fontsize=8)
        ttl.set_text(f"The same packet ({fmt_len(a.packet_length)} \u00d7 {fmt_len(a.packet_width)}; dotted = initial 2\u03c3) at the same point "
                     f"of the same region (b = {a.b_over_rs:g} R_S) in two black holes\n"
                     f"A = {a.A:g}, B = {a.B:g} nm\u00b2   |   common scale of the packet panels: \u00b1{fmt_len(ext[k])}")

    FuncAnimation(fig, update, frames=len(fracs)).save(out, writer=PillowWriter(fps=15), dpi=dpi)
    plt.close(fig)
    print("Saved", out, f"({len(fracs)} frames)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-bh-size", type=float, default=REAL_BH_SIZE_UM, help="M of the real black hole [um] (1.5e9 = 1.5 km)")
    p.add_argument("--opt-bh-size", type=float, default=OPT_BH_SIZE_UM, help="M of the optical black hole [um]")
    p.add_argument("--b-over-rs", type=float, default=B_OVER_RS)
    p.add_argument("--start-over-rs", type=float, default=START_OVER_RS)
    p.add_argument("--packet-length", type=float, default=PACKET_LENGTH_UM, help="physical rms length of the packet [um]")
    p.add_argument("--packet-width", type=float, default=PACKET_WIDTH_UM, help="physical rms width of the packet [um]")
    p.add_argument("--A", type=float, default=CAUCHY_A, help="Cauchy A")
    p.add_argument("--B", type=float, default=CAUCHY_B, help="Cauchy B [nm^2]")
    p.add_argument("--lam0", type=float, default=LAMBDA0_NM)
    p.add_argument("--lam-sigma", type=float, default=LAMBDA_SIGMA_NM)
    p.add_argument("--n", type=int, default=N_PHOTONS)
    p.add_argument("--sweep", type=lambda s: [float(x) for x in s.split(",")], default=[2.5, 25, 250, 2500, 25000, 2.5e6, 2.5e8, 1.5e9],
                   help="black-hole sizes M [um] for the sweep at fixed packet (optical only up to 1e5)")
    p.add_argument("--fractions", type=lambda s: [float(x) for x in s.split(",")], default=[0, 0.3, 0.45, 0.55, 0.7, 1.0])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--gif", action="store_true", help="also write a side-by-side animation of the three cases")
    p.add_argument("--gif-step", type=int, default=1, help="use every n-th frame of the animation")
    p.add_argument("--gif-dpi", type=int, default=70)
    p.add_argument("--no-sweep", action="store_true", help="skip the black-hole-size sweep (faster)")
    p.add_argument("--colour-stretch", choices=["auto", "on", "off"], default=o.COLOUR_STRETCH,
                   help="stretch the wavelength colours over the packet's spectrum (default: the optical 3-D "
                        "program's COLOUR_STRETCH = %(default)s)")
    p.add_argument("--edge-over-rs", type=lambda s_: None if s_.lower() == "none" else float(s_), default=EDGE_OVER_RS,
                   help="radius of the optical device / R_S, vacuum outside (default: the 3-D programs', %(default)s); "
                        "'none' = the old unbounded dispersive medium")
    p.add_argument("--emit-at-start", action=argparse.BooleanOptionalAction, default=EMIT_AT_START,
                   help="GR: spectrum measured at the start point (default: the 3-D programs', %(default)s)")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    Mg, Mo = a.real_bh_size, a.opt_bh_size
    print(f"packet: {fmt_len(a.packet_length)} x {fmt_len(a.packet_width)} (rms length x width), "
          f"{a.lam0:g} nm, {a.lam_sigma:g} nm wide spectrum")
    print(f"region: b = {a.b_over_rs:g} R_S, start = {a.start_over_rs:g} R_S  -> identical central trajectory in units of R_S")
    print("model (as the 3-D programs): optical " + (f"device of radius {a.edge_over_rs:g} R_S in vacuum, packet created at "
          f"the start radius in vacuum" if a.edge_over_rs is not None else "unbounded dispersive medium (old model)")
          + "; GR packet created at the start radius, spectrum measured " + ("there" if a.emit_at_start else "at infinity")
          + "; every run lasts until the central ray is back at the start radius\n")

    # ---------------------------------------------------------------- the three cases
    nfr = 121 if a.gif else 61
    cg, rg, sg = gr_case(Mg, a, a.n, nfr)
    c0, r0, s0, obh0 = opt_case(Mo, a, a.n, 0.0, nfr)
    c1, r1, s1, obh1 = opt_case(Mo, a, a.n, a.B, nfr)
    cases = [("GR, real black hole", cg, rg, sg, "frac_captured", Mg),
             ("optical, no dispersion (B = 0)", c0, r0, s0, "frac_abs", Mo),
             (f"optical, B = {a.B:g} nm\u00b2", c1, r1, s1, "frac_abs", Mo)]

    # ---------------------------------------------------------------- gradient per packet size
    rows, _, Rc = analogue_check(a.b_over_rs, a.start_over_rs, edge_over_rs=a.edge_over_rs)
    k = len(rows) // 2
    db = rows[k + 1][0] - rows[k - 1][0]
    dadb_gr = abs(rows[k + 1][1] - rows[k - 1][1]) / db          # d(swept angle)/db, per M
    dadb_op = abs(rows[k + 1][2] - rows[k - 1][2]) / db

    def grad_lnn(obh, res):
        rc = np.linalg.norm(res["pos"][:, 0, :].astype(float), axis=1)
        rc = rc[rc > obh.r_sim + 0.05]
        if getattr(obh, "R", None) is not None:                       # device: the index that bends the rays
            return np.max(np.abs(obh.path_index(rc)[1]))
        lam = np.full_like(rc, a.lam0)
        h = 1e-5
        return np.max(np.abs((obh.n_wavelength(rc + h, lam) - obh.n_wavelength(rc - h, lam)) / (2 * h) / obh.n_wavelength(rc, lam)))

    rc_g = res_r = np.asarray(rg["r"][:, 0], float)
    grad_gr = np.max(1.0 / (rc_g ** 2 * (1 - 2.0 / rc_g)))          # |grad ln sqrt(-g_tt)| = 1/(r^2 f)  [1/M]
    grad_op = grad_lnn(obh0, r0)

    print(f"{'case':<36} {'R_S':>9} | {'sigma/R_S':>10} | {'|grad ln(n or g)| x sigma_perp':>30} | "
          f"{'diff. deflection across packet':>30}")
    for (name, cfg, res, st, fk, M), gr_, dadb in zip(cases, (grad_gr, grad_op, grad_op), (dadb_gr, dadb_op, dadb_op)):
        sp = cfg["sigma_perp"]                                        # sigma_perp in M
        print(f"{name:<36} {fmt_len(2 * M):>9} | {sp / 2:10.3g} | {gr_ * sp:30.3g} | {dadb * sp:26.3g} rad")
    print(f"\n-> gradient per packet size, real hole / optical hole = {cg['sigma_perp'] / c0['sigma_perp']:.2g} "
          f"(= M_optical / M_real), i.e. the packet sees ~{c0['sigma_perp'] / cg['sigma_perp']:.1e} x less variation of the metric")

    print(f"\n{'case':<36} | {'sigma_L':>9} {'sigma_W':>9} {'sigma_H':>12} | {'final sigma_L':>13} | {'absorbed':>8} | {'dispersive lag':>14}")
    print(f"{'  (final / initial rms size)':<36} | {'(along)':>9} {'(across)':>9} {'(across)':>12} |")
    S = []
    for i_, (name, cfg, res, st, fk, M) in enumerate(cases):
        m = summary(res, st, fk)
        S.append(m)
        lag = "" if np.isnan(m["lag"]) or i_ != 2 else fmt_len(m["lag"] * M)
        print(f"{name:<36} | {m['par1'] / m['par0']:9.3f} {m['in1'] / m['in0']:9.3f} {m['out1'] / m['out0']:12.3f} | "
              f"{fmt_len(m['par1'] * M):>13} | {100 * m['absorbed']:7.1f}% | {lag:>14}")

    # ---------------------------------------------------------------- figure 1: same packet, same points of the path
    out1 = figure_same_packet(cases, a, os.path.join(a.outdir, "same_packet_two_black_holes.png"))[0]
    write_captions(a, cases, os.path.join(a.outdir, "same_packet_captions.txt"))

    if a.gif:
        make_gif(cases, a, os.path.join(a.outdir, "same_packet_two_black_holes.gif"), every=a.gif_step, dpi=a.gif_dpi)
    if a.no_sweep:
        return

    # ---------------------------------------------------------------- figure 2: sweep of the hole size at fixed packet
    print("\nSweep of the black-hole size, packet fixed (same b/R_S).  final/initial rms size; optical only up to R_S = 0.2 m")
    print(f"{'R_S':>9} | {'sigma_perp/R_S':>14} | {'GR: sig_L':>9} {'sig_W':>9} {'sig_H':>7} | {'opt B=0: sig_L':>14} {'sig_W':>9} {'sig_H':>7} | "
          f"{'opt B: along':>12} | {'lag [um]':>9} | absorbed GR/B=0/B")
    sw = []
    for M in a.sweep:
        _, rg_, sg_ = gr_case(M, a, 2000)
        mg = summary(rg_, sg_, "frac_captured")
        m0 = m1 = None
        if M <= 1e5:
            _, r0_, s0_, _ = opt_case(M, a, 2000, 0.0)
            _, r1_, s1_, _ = opt_case(M, a, 2000, a.B)
            m0, m1 = summary(r0_, s0_, "frac_abs"), summary(r1_, s1_, "frac_abs")
        sw.append((2 * M, a.packet_width / (2 * M), mg, m0, m1))
        if m0 is not None:
            print(f"{fmt_len(2 * M):>9} | {a.packet_width / (2 * M):14.3g} | {mg['par1'] / mg['par0']:9.3f} {mg['in1'] / mg['in0']:9.2f} "
                  f"{mg['out1'] / mg['out0']:7.2f} | {m0['par1'] / m0['par0']:14.3f} {m0['in1'] / m0['in0']:9.2f} {m0['out1'] / m0['out0']:7.2f} | "
                  f"{m1['par1'] / m1['par0']:12.2f} | {(m1['lag'] - m0['lag']) * M:9.1f} | "
                  f"{100 * mg['absorbed']:.0f}% / {100 * m0['absorbed']:.0f}% / {100 * m1['absorbed']:.0f}%")
        else:
            print(f"{fmt_len(2 * M):>9} | {a.packet_width / (2 * M):14.3g} | {mg['par1'] / mg['par0']:9.3f} {mg['in1'] / mg['in0']:9.2f} "
                  f"{mg['out1'] / mg['out0']:7.2f} |{'':>14} {'':>9} {'':>7} |{'':>12} |{'':>9} | {100 * mg['absorbed']:.0f}%")
    figure_size_sweep(sw, dadb_gr, dadb_op, a, os.path.join(a.outdir, "same_packet_size_sweep.png"))


if __name__ == "__main__":
    main()
