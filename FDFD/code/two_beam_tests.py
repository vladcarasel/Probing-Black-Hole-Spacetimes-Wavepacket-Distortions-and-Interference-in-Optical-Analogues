"""Two non-circular tests of the two-beam interference (lambda = 1 um, lambda/20).

1. Path change (Michelson-style): the right source is moved up its absorbing
   channel by delta, shortening that arm. The solver must propagate the
   change; the prediction, fixed in advance, is a fringe shift of delta/lambda
   fringes. The shift is measured as the change of arg(E_L conj(E_R)) at the
   geodesic crossing point, divided by 2 pi: no fit, no predicted wavenumber.
   The medium does not change, so one factorisation serves every delta.

2. Impact parameter: the two-beam setup is solved for several b_inf, each
   with its own medium. The spacing is measured as in
   two_beam_interference.measured_spacing (model-free) and compared with
   lambda / (2 n sin(theta/2)), theta and n taken from the geodesics of that
   b_inf. The range of n met along the measurement line is also reported.

Usage:
    python two_beam_tests.py
"""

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
RESOLUTION = 20
PML_THICKNESS = 1.2                        # in wavelengths
DELTAS = np.arange(0, 2.01, 0.25)          # source displacement / lambda
B_VALUES = (4.6, 5.0, 5.4)
OUTPUT_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "fdfd_two_beam_tests"))


def setup(b_inf):
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b_inf)
    edges, n_values = build_kn_annuli(
        T.A, T.RHO_Q, b_inf, T.ELL_SIGN, p_min, P0, N_ANNULI_KN
    )
    domain = max(60 * WAVELENGTH, T.MIN_DOMAIN)
    fdfd = FDFD2D(domain, domain, WAVELENGTH / RESOLUTION, WAVELENGTH,
                  int(round(PML_THICKNESS * RESOLUTION)))
    fdfd.set_annular_permittivity(
        0.0, 0.0, edges * M, n_values, n_values[-1] ** 2 - 1j * np.pi,
    )
    fdfd.set_gaussian_beam_source(b_inf * M, WAVELENGTH / 2, P0 * M)
    J_R = fdfd.J_z.copy()
    fdfd.set_gaussian_beam_source(-b_inf * M, WAVELENGTH / 2, P0 * M)
    J_L = fdfd.J_z.copy()
    _, _, rho, phi = kerr_newman_geodesic_xy(
        T.A, T.RHO_Q, b_inf, T.ELL_SIGN, P0, p_min + 0.01
    )
    geodesic = _geodesic_rotated_xy(rho, phi, b_inf, P0, M)
    lu = splu(fdfd.build_system()[0])
    return fdfd, J_L, J_R, lu, geodesic


def path_test():
    fdfd, J_L, J_R, lu, geodesic = setup(5.4)
    shape = (fdfd.Nx, fdfd.Ny)
    y_c = T.crossing_prediction(fdfd, geodesic)[0]
    ix = np.argmin(np.abs(fdfd.x))
    iy = np.argmin(np.abs(fdfd.y - y_c))
    line = np.abs(fdfd.x) <= 3.0
    E_L = lu.solve(-J_L.ravel()).reshape(shape)
    phases, profiles = [], []
    for d in DELTAS:
        cells = int(round(d * RESOLUTION))
        J = np.roll(J_R, cells, axis=1)        # move the source up (+y)
        E_R = lu.solve(-J.ravel()).reshape(shape)
        mutual = E_L * np.conj(E_R)
        phases.append(np.angle(mutual[ix, iy]))
        profiles.append(2 * np.real(mutual[line, iy]))
    shift = np.abs(np.unwrap(phases) - phases[0]) / (2 * np.pi)
    slope = np.polyfit(DELTAS, shift, 1)[0]
    print("path test: delta/lambda, measured fringe shift")
    for d, s in zip(DELTAS, shift):
        print(f"  {d:5.2f}  {s:6.3f}")
    print(f"  slope {slope:.3f} fringes per wavelength (predicted 1)")
    keep = [i for i, d in enumerate(DELTAS) if d in (0.0, 0.5, 1.0)]
    np.savez(os.path.join(OUTPUT_DIR, "path_change_results.npz"),
             deltas=DELTAS, shift=shift, x=fdfd.x[line],
             profiles=np.array([profiles[i] for i in keep]),
             profile_deltas=DELTAS[keep])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor="white")
    x = fdfd.x[line]
    for d, p in zip(DELTAS, profiles):
        if np.isclose(d % 0.5, 0) and d <= 1.0:
            ax0.plot(x, p / np.abs(profiles[0]).max(), lw=1.2,
                     label=rf"$\delta={d:g}\lambda$")
    ax0.set_xlabel("x [μm] along the line through the crossing point")
    ax0.set_ylabel("interference term (normalised)")
    ax0.legend(fontsize=9, ncol=3)
    ax0.grid(alpha=0.3)
    ax1.plot(DELTAS, shift, "o", color="C0", label="FDFD")
    ax1.plot(DELTAS, DELTAS, "--", color="C3", label=r"predicted: $\delta/\lambda$")
    ax1.set_xlabel(r"source displacement $\delta/\lambda$")
    ax1.set_ylabel("fringe shift [fringes]")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "path_change.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def impact_test():
    rows = []
    for b in B_VALUES:
        fdfd, J_L, J_R, lu, geodesic = setup(b)
        shape = (fdfd.Nx, fdfd.Ny)
        E_L = lu.solve(-J_L.ravel()).reshape(shape)
        E_R = lu.solve(-J_R.ravel()).reshape(shape)
        y_c, _, theta, n_c, predicted = T.crossing_prediction(fdfd, geodesic)
        measured = T.measured_spacing(fdfd, 2 * np.real(E_L * np.conj(E_R)),
                                      y_c)
        iy = np.argmin(np.abs(fdfd.y - y_c))
        n_line = np.sqrt(fdfd.eps_r[np.abs(fdfd.x) <= 4.0, iy].real)
        s = 2 * np.sin(np.radians(theta) / 2)
        lo, hi = WAVELENGTH / (s * n_line.max()), WAVELENGTH / (s * n_line.min())
        rows.append((b, y_c, theta, n_c, predicted, lo, hi, measured))
        print(f"b = {b}: crossing y = {y_c:.2f} um, theta = {theta:.1f} deg, "
              f"n = {n_c:.3f} (line {n_line.min():.3f}-{n_line.max():.3f}); "
              f"predicted {predicted:.3f} um (range {lo:.3f}-{hi:.3f}), "
              f"measured {measured:.3f} um", flush=True)
    np.save(os.path.join(OUTPUT_DIR, "impact_parameter.npy"), np.array(rows))


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path_test()
    impact_test()
