"""FDFD2D with the textbook stretched-coordinate PML.

fdfd.FDFD2D discretizes  d/dx (1/s_x dE/dx) + d/dy (1/s_y dE/dy) + k0^2 eps E,
i.e. it applies the stretch factor once. The stretched-coordinate PML of
Chew & Weedon (1994) and Shin & Fan (2012) replaces every derivative d/dx by
(1/s_x) d/dx, so a second derivative carries the factor twice:

    (1/s_x) d/dx (1/s_x dE/dx) + (1/s_y) d/dy (1/s_y dE/dy) + k0^2 eps E = -J

Only the PML changes: in the physical domain s_x = s_y = 1 and both operators
coincide. The extra factor is taken at the cell centre, the inner one stays
averaged onto the cell edges as in fdfd.py.
"""

import numpy as np
from scipy import sparse

from fdfd import FDFD2D


def _edges(s):
    fwd = np.ones_like(s)
    fwd[:-1] = 0.5 * (s[:-1] + s[1:])
    fwd[-1] = s[-1]
    bwd = np.ones_like(s)
    bwd[1:] = 0.5 * (s[:-1] + s[1:])
    bwd[0] = s[0]
    return fwd, bwd


class FDFD2DTextbook(FDFD2D):

    def build_system(self):
        Nx, Ny, N = self.Nx, self.Ny, self.N
        dx2 = self.dx ** 2
        sx_fwd, sx_bwd = _edges(self.sx)
        sy_fwd, sy_bwd = _edges(self.sy)
        ix = np.repeat(np.arange(Nx), Ny)
        iy = np.tile(np.arange(Ny), Nx)
        m = np.arange(N)
        # Same as fdfd.FDFD2D.build_system, with the outer 1/s at the centre.
        ISX_F = 1.0 / (self.sx[ix] * sx_fwd[ix])
        ISX_B = 1.0 / (self.sx[ix] * sx_bwd[ix])
        ISY_F = 1.0 / (self.sy[iy] * sy_fwd[iy])
        ISY_B = 1.0 / (self.sy[iy] * sy_bwd[iy])

        diag = -(ISX_F + ISX_B + ISY_F + ISY_B) / dx2 + self.k0 ** 2 * self.eps_r.ravel()
        xp, xm, yp, ym = ix < Nx - 1, ix > 0, iy < Ny - 1, iy > 0
        rows = np.concatenate([m, m[xp], m[xm], m[yp], m[ym]])
        cols = np.concatenate([m, m[xp] + Ny, m[xm] - Ny, m[yp] + 1, m[ym] - 1])
        vals = np.concatenate([diag, ISX_F[xp] / dx2, ISX_B[xm] / dx2,
                               ISY_F[yp] / dx2, ISY_B[ym] / dx2])
        A = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
        return A, -self.J_z.ravel()
