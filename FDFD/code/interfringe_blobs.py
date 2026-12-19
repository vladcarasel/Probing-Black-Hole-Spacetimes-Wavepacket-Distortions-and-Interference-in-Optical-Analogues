"""Automated red-blob interfringe measurement in the square of interest.

Reads the Ez_lambda_*.npz fields written by reEz_wavelength_sweep.py.

Where two waves cross, Re(E_z) = A cos(k_A.r) + B cos(k_B.r) breaks the
wavefronts of one wave into a lattice of red/blue blobs. The interfringe
distance d measured here is the distance between two consecutive red blobs
along a wavefront of wave A (the wave travelling up-left), i.e. the blob-to-blob
step v with

    k_A . v = 0      (stay on the same wavefront of A)
    k_B . v = 2 pi   (wave B advances exactly one wavelength)

so that d = |v| = lambda / (n sin(theta)), theta being the crossing angle.

Procedure, for each wavelength:
1. Red blobs: local maxima of Re(E_z), refined to sub-pixel accuracy with a
   parabola fit.
2. Around each blob, a Gaussian-windowed 2D FFT of the complex field gives the
   local wavevectors k_A (strongest peak travelling up-left) and k_B (strongest
   peak travelling up-right). Blobs where the weaker of the two waves carries
   less than MIN_POWER_RATIO of the stronger one's power, or where the waves
   cross at less than MIN_CROSSING_ANGLE, are skipped: there is no clean
   two-wave interference there.
3. The step v predicted from (k_A, k_B) is used only to look for the partner
   blob; d is the measured distance between the two blob centres.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from reEz_wavelength_sweep import OUTPUT_DIR, SQUARE


WAVELENGTHS = (0.3, 0.6, 1.0, 1.3, 1.6)
# Direction sectors (deg) of the two crossing waves in the square.
SECTOR_A = (120.0, 190.0)   # up-left
SECTOR_B = (20.0, 110.0)    # up-right
K_BAND = (0.8, 1.6)         # |k| / k0 accepted for either wave
WINDOW = 3.0                # local FFT window, in wavelengths
MIN_WINDOW = 1.0            # um
MIN_POWER_RATIO = 0.15
MIN_CROSSING_ANGLE = 40.0   # deg; below this the blob lattice is ill-defined
BLOB_THRESHOLD = 0.25       # red blob must exceed this x 99th pct of |Re E|
MATCH_TOL = 0.25            # partner search radius, as a fraction of |v|
N_ARROWS = 30


def _load(wavelength):
    d = np.load(os.path.join(OUTPUT_DIR, f"Ez_lambda_{wavelength:g}um.npz"))
    E = d["E_z"] / np.abs(d["E_z"]).max()
    return d["x"], d["y"], E


def _square_slices(x, y, margin):
    x0, x1, y0, y1 = SQUARE
    ix = np.where((x >= x0 - margin) & (x <= x1 + margin))[0]
    iy = np.where((y >= y0 - margin) & (y <= y1 + margin))[0]
    return slice(ix[0], ix[-1] + 1), slice(iy[0], iy[-1] + 1)


def find_red_blobs(x, y, re, wavelength):
    dx = x[1] - x[0]
    x0, x1, y0, y1 = SQUARE
    inside = ((x[:, None] >= x0) & (x[:, None] <= x1)
              & (y[None, :] >= y0) & (y[None, :] <= y1))
    level = BLOB_THRESHOLD * np.percentile(np.abs(re[inside]), 99)
    size = max(3, int(round(0.35 * wavelength / dx)) | 1)
    peaks = (re == maximum_filter(re, size=size)) & (re > level) & inside
    ix, iy = np.nonzero(peaks)
    keep = (ix > 0) & (ix < len(x) - 1) & (iy > 0) & (iy < len(y) - 1)
    ix, iy = ix[keep], iy[keep]

    def parabola(fm, f0, fp):
        den = fm - 2 * f0 + fp
        return np.where(den != 0, 0.5 * (fm - fp) / den, 0.0)

    sx = parabola(re[ix - 1, iy], re[ix, iy], re[ix + 1, iy])
    sy = parabola(re[ix, iy - 1], re[ix, iy], re[ix, iy + 1])
    return np.c_[x[ix] + sx * dx, y[iy] + sy * dx], np.c_[ix, iy]


def _sector_peak(P, KX, KY, k0, sector):
    K = np.hypot(KX, KY)
    ang = np.degrees(np.arctan2(KY, KX)) % 360
    lo, hi = sector
    in_sector = ((ang >= lo % 360) & (ang <= hi % 360) if hi <= 360
                 else (ang >= lo) | (ang <= hi % 360))
    mask = in_sector & (K > K_BAND[0] * k0) & (K < K_BAND[1] * k0)
    if not np.any(mask):
        return None, 0.0
    i = np.argmax(np.where(mask, P, -1))
    return np.array([KX.flat[i], KY.flat[i]]), P.flat[i]


def local_wavevectors(x, E, idx, wavelength, n_fft=256):
    dx = x[1] - x[0]
    k0 = 2 * np.pi / wavelength
    half = int(round(max(WINDOW * wavelength, MIN_WINDOW) / dx / 2))
    i, j = idx
    patch = E[i - half:i + half + 1, j - half:j + half + 1]
    if patch.shape != (2 * half + 1, 2 * half + 1):
        return None
    u = np.arange(-half, half + 1)
    taper = np.exp(-(u[:, None] ** 2 + u[None, :] ** 2) / (2 * (half / 2) ** 2))
    P = np.abs(np.fft.fft2(patch * taper, s=(n_fft, n_fft))) ** 2
    k = np.fft.fftfreq(n_fft, dx) * 2 * np.pi
    KX, KY = np.meshgrid(k, k, indexing="ij")
    kA, pA = _sector_peak(P, KX, KY, k0, SECTOR_A)
    kB, pB = _sector_peak(P, KX, KY, k0, SECTOR_B)
    if kA is None or kB is None or min(pA, pB) < MIN_POWER_RATIO * max(pA, pB):
        return None
    theta = np.degrees(np.arccos(kA @ kB / np.linalg.norm(kA) / np.linalg.norm(kB)))
    if theta < MIN_CROSSING_ANGLE:
        return None
    return kA, kB


def measure(wavelength):
    x, y, E = _load(wavelength)
    margin = max(WINDOW * wavelength, MIN_WINDOW)
    sx, sy = _square_slices(x, y, margin)
    x, y, E = x[sx], y[sy], E[sx, sy]
    blobs, idx = find_red_blobs(x, y, E.real, wavelength)
    tree = cKDTree(blobs)
    pairs = []
    for p, ij in zip(blobs, idx):
        ks = local_wavevectors(x, E, ij, wavelength)
        if ks is None:
            continue
        kA, kB = ks
        v_pred = np.linalg.solve(np.vstack([kA, kB]), [0.0, 2 * np.pi])
        dist, j = tree.query(p + v_pred)
        if dist < MATCH_TOL * np.linalg.norm(v_pred):
            v = blobs[j] - p
            theta = np.degrees(np.arccos(
                kA @ kB / np.linalg.norm(kA) / np.linalg.norm(kB)))
            pairs.append((p, blobs[j], np.linalg.norm(v),
                          np.linalg.norm(v_pred), theta))
    return x, y, E, blobs, pairs


def _plot(x, y, E, wavelength, blobs=None, pairs=None):
    x0, x1, y0, y1 = SQUARE
    inside = ((x[:, None] >= x0) & (x[:, None] <= x1)
              & (y[None, :] >= y0) & (y[None, :] <= y1))
    vmax = np.percentile(np.abs(E.real[inside]), 98)
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
    im = ax.pcolormesh(x, y, E.real.T, cmap="bwr", vmin=-vmax, vmax=vmax,
                       shading="gouraud", rasterized=True)
    if blobs is not None:
        ax.plot(blobs[:, 0], blobs[:, 1], ".", color="k", ms=2, alpha=0.5)
    if pairs:
        # Spread the arrows out so they don't overlap.
        chosen = []
        for p, q, d, _, _ in sorted(pairs, key=lambda t: t[0][1]):
            mid = (p + q) / 2
            if all(np.hypot(*(mid - m)) > 1.6 * d for m in chosen):
                chosen.append(mid)
                ax.annotate("", xy=q, xytext=p, arrowprops=dict(
                    arrowstyle="<->", color="black", lw=1.4,
                    shrinkA=0, shrinkB=0))
            if len(chosen) >= N_ARROWS:
                break
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("μm")
    ax.set_ylabel("μm")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\mathrm{Re}(E_z)/\max|E_z|$ (98th pct scale)")
    title = rf"$\mathrm{{Re}}(E_z)$ square, $\lambda={wavelength:g}\,\mu m$"
    if pairs:
        d = np.array([t[2] for t in pairs])
        title += rf": $d={np.median(d):.3f}\,\mu m$ (median of {len(d)} pairs)"
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    suffix = "square_arrows" if pairs is not None else "square_contrast"
    out = os.path.join(OUTPUT_DIR, f"ReEz_lambda_{wavelength:g}um_{suffix}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavelengths", nargs="*", type=float,
                        default=WAVELENGTHS)
    args = parser.parse_args()
    print(f"{'lambda':>7} {'pairs':>6} {'d median':>9} {'IQR':>13} "
          f"{'d pred':>7} {'theta':>6} {'d/lambda':>9}")
    summary = []
    for wavelength in args.wavelengths:
        x, y, E, blobs, pairs = measure(wavelength)
        _plot(x, y, E, wavelength)
        _plot(x, y, E, wavelength, blobs, pairs)
        d = np.array([t[2] for t in pairs])
        q1, q3 = np.percentile(d, [25, 75])
        print(f"{wavelength:7.2f} {len(d):6d} {np.median(d):9.3f} "
              f"[{q1:5.3f},{q3:5.3f}] "
              f"{np.median([t[3] for t in pairs]):7.3f} "
              f"{np.median([t[4] for t in pairs]):5.0f}° "
              f"{np.median(d) / wavelength:9.3f}")
        summary.append((wavelength, d))
    plot_interfringe_vs_lambda(summary)


def plot_interfringe_vs_lambda(summary):
    lams = np.array([lam for lam, _ in summary])
    med = np.array([np.median(d) for _, d in summary])
    q1 = np.array([np.percentile(d, 25) for _, d in summary])
    q3 = np.array([np.percentile(d, 75) for _, d in summary])
    # Standard error of the median, with sigma estimated robustly from the IQR.
    sem = np.array([1.2533 * (np.percentile(d, 75) - np.percentile(d, 25))
                    / 1.349 / np.sqrt(len(d)) for _, d in summary])

    slope, icpt = np.polyfit(lams, med, 1, w=1 / sem)
    r2 = np.corrcoef(lams, med)[0, 1] ** 2
    print(f"fit: d = {slope:.3f} lambda {icpt:+.3f} um, R^2 = {r2:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5), facecolor="white")
    ax.errorbar(lams, med, yerr=[med - q1, q3 - med], fmt="none",
                ecolor="0.6", elinewidth=1, capsize=4,
                label="25–75% of blob pairs")
    ax.errorbar(lams, med, yerr=sem, fmt="o", color="C0", elinewidth=2.5,
                capsize=0, label="median ± standard error")
    lam_fit = np.linspace(0, lams.max() * 1.1, 50)
    ax.plot(lam_fit, slope * lam_fit + icpt, "--", color="C3", lw=1.2,
            label=rf"fit: $d={slope:.3f}\,\lambda{icpt:+.3f}\,\mu m$, "
                  rf"$R^2={r2:.4f}$")
    for lam, m, (_, d) in zip(lams, med, summary):
        ax.annotate(f"N={len(d)}", (lam, m), textcoords="offset points",
                    xytext=(8, -12), fontsize=8, color="0.4")
    ax.set_xlim(0, lam_fit[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$\lambda$ [μm]")
    ax.set_ylabel(r"blob spacing $d$ [μm]")
    ax.set_title(r"Red-blob spacing in square "
                 rf"$x\in[{SQUARE[0]:g},{SQUARE[1]:g}]$, "
                 rf"$y\in[{SQUARE[2]:g},{SQUARE[3]:g}]$ μm", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "interfringe_vs_lambda.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
