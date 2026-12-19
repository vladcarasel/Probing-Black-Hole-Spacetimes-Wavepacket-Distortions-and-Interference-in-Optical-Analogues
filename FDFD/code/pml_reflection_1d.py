"""Reflection of the PML of fdfd.py at a single interface, in 1D.

A line source in vacuum sends a plane wave (wavenumber k0 cos(theta) along x)
into the right PML; the reflected amplitude is fitted between source and PML.
Compared: the PML of fdfd.FDFD2D, which applies 1/s once,
d/dx (1/s dE/dx), and the textbook stretched-coordinate PML, which applies it
twice, (1/s) d/dx (1/s dE/dx). Same profile as fdfd.py (cubic, R = 1e-8),
thickness 1.2 lambda, and the same discretization.

Usage:
    python pml_reflection_1d.py
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from fdfd import build_pml_stretch


def reflection(form, resolution, theta_deg, wavelength=1.0, pml_thickness=1.2):
    k0 = 2 * np.pi / wavelength
    dx = wavelength / resolution
    n_pml = int(round(pml_thickness * resolution))
    n_phys = 40 * resolution
    N = n_phys + 2 * n_pml
    s = build_pml_stretch(N, n_pml, dx, k0)
    s_fwd = np.ones(N, complex)
    s_fwd[:-1] = 0.5 * (s[:-1] + s[1:])
    s_fwd[-1] = s[-1]
    s_bwd = np.ones(N, complex)
    s_bwd[1:] = 0.5 * (s[:-1] + s[1:])
    s_bwd[0] = s[0]
    outer = 1 / s if form == "textbook" else np.ones(N)
    kt2 = (k0 * np.cos(np.radians(theta_deg))) ** 2
    A = sparse.diags([-(1 / s_fwd + 1 / s_bwd) * outer / dx ** 2 + kt2,
                      outer[:-1] / s_fwd[:-1] / dx ** 2,
                      outer[1:] / s_bwd[1:] / dx ** 2], [0, 1, -1], format="csc")
    b = np.zeros(N, complex)
    b[n_pml + n_phys // 4] = 1.0
    E = spsolve(A, b)
    # Fit E = a exp(-ikx) + r a exp(+ikx) between the source and the PML,
    # with the wavenumber of the discrete scheme.
    k = np.arccos(1 - kt2 * dx ** 2 / 2) / dx
    i = np.arange(n_pml + n_phys // 2, n_pml + 3 * n_phys // 4)
    basis = np.stack([np.exp(-1j * k * i * dx), np.exp(1j * k * i * dx)], 1)
    a, r = np.linalg.lstsq(basis, E[i], rcond=None)[0]
    return abs(r / a)


if __name__ == "__main__":
    print(f"{'res':>4} {'angle':>6} {'current |r|':>12} {'textbook |r|':>13}")
    for resolution in (10, 25):
        for theta in (0, 30, 60, 75):
            print(f"{resolution:4d} {theta:5d}° {reflection('current', resolution, theta):12.1e} "
                  f"{reflection('textbook', resolution, theta):13.1e}")
