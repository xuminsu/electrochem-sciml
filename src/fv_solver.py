"""
Finite-volume solver for the dimensionless reaction-diffusion BVP

    c'' = Da c,   c'(0) = Sh c(0),   c(1) = 1.

Cell-centred finite volumes on a uniform grid of N cells. Diffusion is
discretised with two-point flux; the homogeneous reaction is an implicit
sink; the Robin electrode condition and the Dirichlet bulk condition are
imposed through ghost-cell / face relations. The result is a tridiagonal
linear system solved with Thomas' algorithm.

This is the "mechanistic" reference the ML models are checked against, and
mirrors the finite-volume multi-scale CO2RR modelling this project is built
around.
"""

import numpy as np
from scipy.linalg import solve_banded


def solve_fv(Da, Sh, N=200):
    """Return (x_centres, c) for the dimensionless BVP on N cells."""
    h = 1.0 / N
    x = (np.arange(N) + 0.5) * h  # cell centres in (0, 1)

    # tridiagonal coefficients: lower, diag, upper
    lo = np.zeros(N)
    di = np.zeros(N)
    up = np.zeros(N)
    b = np.zeros(N)

    for i in range(N):
        # diffusive fluxes across the two faces of cell i (units of 1/h)
        # interior faces contribute D/h between neighbours
        aW = 1.0 / h  # west face conductance
        aE = 1.0 / h  # east face conductance

        # reaction sink integrated over the cell:  Da * c_i * h
        react = Da * h

        if i == 0:
            # west face is the electrode (x=0). Flux INTO the domain across it:
            #   c'(0) = Sh c(0)  ->  face flux = Sh * c_face.
            # Approximate the face value by the first cell centre (2nd order-ish
            # for a boundary layer resolved by many cells).
            # net west contribution acts like a conductance of Sh at the wall
            di[i] += Sh          # wall Robin term
            aW = 0.0             # no diffusive neighbour to the west
        if i == N - 1:
            # east face is the Dirichlet bulk boundary c(1) = 1, located a
            # half-cell (h/2) beyond the last centre -> conductance 2/h.
            aE = 2.0 / h
            b[i] += aE * 1.0     # c_bulk* = 1

        di[i] += aW + aE + react
        if i > 0:
            lo[i] = -aW
        if i < N - 1:
            up[i] = -aE

    # assemble banded form for solve_banded ([upper; diag; lower])
    ab = np.zeros((3, N))
    ab[0, 1:] = up[:-1]
    ab[1, :] = di
    ab[2, :-1] = lo[1:]
    c = solve_banded((1, 1), ab, b)
    return x, c


def surface_conc_fv(Da, Sh, N=200):
    """Extrapolate c at the electrode face x=0 from the FV field."""
    x, c = solve_fv(Da, Sh, N)
    # linear extrapolation from the first two cell centres to x=0
    c0 = c[0] + (c[1] - c[0]) * (0.0 - x[0]) / (x[1] - x[0])
    return float(c0)


def current_fv(Da, Sh, N=200):
    """Dimensionless current density ~ Sh * c(0) from the FV solution."""
    return Sh * surface_conc_fv(Da, Sh, N)
