"""Which rays from the beam reach the square below the black hole, and how?

The FDFD beam leaves its absorbing channel with a width of about one
wavelength, so it diverges: its rays leave the mouth of the channel with a
spread of directions, i.e. of impact parameters. This script traces a fan of
such rays through the continuous index profile of the extremal
Reissner-Nordstrom case, with the ray equation
    dt/ds = grad ln n - (t . grad ln n) t,
and reports the launch tilts of the rays that cross the square of
reEz_wavelength_sweep.py, with their directions of travel there (degrees from
the +x axis; -90 is straight down).
"""

import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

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
from Kerr_Newman import refractive_index_kn_continuous
from plots_fdfd import M, P0
from reEz_wavelength_sweep import A, B_INF, ELL_SIGN, RHO_Q, SQUARE


MAX_TILT = 40.0     # deg, half-width of the fan (positive tilts to the left)
N_TILTS = 321
CHANNEL_HALF_WIDTH = 0.5   # um, launch points across the mouth of the channel


def main():
    p_min = kn_auto_P_min(A, RHO_Q, B_INF)
    R0, R_min = P0 * M, p_min * M
    R_grid = np.linspace(R_min, R0, 4000)
    n_grid = refractive_index_kn_continuous(R_grid / M, A, RHO_Q, B_INF,
                                            ELL_SIGN, P0)
    dlnn = np.gradient(np.log(n_grid), R_grid)

    def rhs(s, u):
        x, y, tx, ty = u
        R = np.hypot(x, y)
        g = np.interp(R, R_grid, dlnn) if R < R0 else 0.0
        gx, gy = g * x / R, g * y / R
        dot = tx * gx + ty * gy
        return [tx, ty, gx - dot * tx, gy - dot * ty]

    def absorbed(s, u):
        return np.hypot(u[0], u[1]) - R_min
    absorbed.terminal = True

    def escaped(s, u):
        return np.hypot(u[0], u[1]) - 3 * R0
    escaped.terminal = True

    x_beam = B_INF * M
    y_entry = -np.sqrt(R0 ** 2 - x_beam ** 2)
    x0, x1, y0, y1 = SQUARE
    print(f"launch from y = {y_entry:.2f} um, x = {x_beam:.1f} "
          f"+/- {CHANNEL_HALF_WIDTH} um")
    for tilt in np.linspace(-MAX_TILT, MAX_TILT, N_TILTS):
        directions = []
        for x_start in np.linspace(x_beam - CHANNEL_HALF_WIDTH,
                                   x_beam + CHANNEL_HALF_WIDTH, 3):
            a = np.radians(tilt)
            sol = solve_ivp(rhs, [0, 300],
                            [x_start, y_entry, -np.sin(a), np.cos(a)],
                            max_step=0.05, events=[absorbed, escaped])
            X, Y, TX, TY = sol.y
            inside = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            if inside.any():
                directions.append(np.degrees(np.arctan2(TY[inside],
                                                        TX[inside])))
        if directions:
            d = np.concatenate(directions)
            print(f"tilt {tilt:6.2f} deg: direction in the square "
                  f"median {np.median(d):5.0f}, range [{d.min():4.0f}, "
                  f"{d.max():4.0f}] deg")


if __name__ == "__main__":
    main()
