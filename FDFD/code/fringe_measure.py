"""Fringe spacing of the two-beam interference, measured and predicted
consistently with a single refractive index.

* Prediction: Lambda = lambda / (2 n sin(theta/2)), with theta the angle
  between the two null geodesics where they cross the symmetry axis, and n
  the index of the annulus that contains the crossing point.
* Measurement: dominant period of the interference term 2 Re(E_L conj(E_R))
  along the horizontal line through the crossing point, restricted to the
  part of that line inside the same annulus (Hann window, peak of the
  zero-padded Fourier transform, as two_beam_interference.measured_spacing).
  Measurement and prediction therefore refer to the same index.
* Uncertainty: the measurement repeated with a window of 3/4 of that length.
"""

from types import SimpleNamespace

import numpy as np

import two_beam_interference as T
from cases import kn_auto_P_min
from geodesics import kerr_newman_geodesic_xy
from plots_fdfd import M, N_ANNULI_KN, P0, _geodesic_rotated_xy
from ray_tracing_snell import build_kn_annuli


def crossing(b):
    """Height y_c of the geodesic crossing point and crossing angle theta."""
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b)
    _, _, rho, phi = kerr_newman_geodesic_xy(T.A, T.RHO_Q, b, T.ELL_SIGN, P0,
                                             p_min + 0.01)
    X, Y = _geodesic_rotated_xy(rho, phi, b, P0, M)
    i = np.where(np.diff(np.sign(X)) != 0)[0][0]
    y_c = Y[i] + X[i] / (X[i] - X[i + 1]) * (Y[i + 1] - Y[i])
    direction = np.arctan2(Y[i + 1] - Y[i], X[i + 1] - X[i])
    return y_c, abs(2 * direction - np.pi)


def crossing_annulus(b, y_c):
    """Index of the annulus containing the crossing point and the half-length
    of the horizontal line through that point inside the annulus (um)."""
    p_min = kn_auto_P_min(T.A, T.RHO_Q, b)
    edges, n_values = build_kn_annuli(T.A, T.RHO_Q, b, T.ELL_SIGN, p_min, P0,
                                      N_ANNULI_KN)
    R = edges * M
    i = np.where((R[:-1] >= y_c) & (R[1:] < y_c))[0][0]
    return n_values[i], np.sqrt(R[i] ** 2 - y_c ** 2)


def predicted(b, wavelength):
    y_c, theta = crossing(b)
    n, _ = crossing_annulus(b, y_c)
    return wavelength / (2 * n * np.sin(theta / 2))


def measured(x, y, E_L, E_R, b, wavelength, scale=1.0):
    y_c, _ = crossing(b)
    _, half = crossing_annulus(b, y_c)
    grid = SimpleNamespace(x=x, y=y, dx=x[1] - x[0])
    T.WAVELENGTH = wavelength      # sets the low-frequency cut-off
    cross = 2 * np.real(np.asarray(E_L) * np.conj(np.asarray(E_R)))
    return T.measured_spacing(grid, cross, y_c, half_width=scale * half)


def report(x, y, E_L, E_R, b, wavelength):
    """Measured spacing, window uncertainty and predicted spacing."""
    m = measured(x, y, E_L, E_R, b, wavelength)
    m_short = measured(x, y, E_L, E_R, b, wavelength, scale=0.75)
    return m, abs(m - m_short), predicted(b, wavelength)
