"""
Model problem: steady 1-D reaction-diffusion of a reactant near a planar
electrode, inspired by electrochemical CO2 reduction (CO2RR).

Dimensional form (concentration c of dissolved reactant, e.g. CO2):

    D c''(x) - k c(x) = 0,          x in [0, L]
    D c'(0) = k_s c(0)              (electrode: 1st-order surface reaction)
    c(L)    = c_bulk               (edge of the diffusion layer)

Here D is the diffusivity, k a homogeneous consumption rate, k_s the
electrochemical surface rate constant. k_s carries the applied overpotential
through a Butler-Volmer / Tafel relation:

    k_s(eta) = k0 * exp(alpha * F * eta / (R * T))

Non-dimensionalisation  (x* = x/L,  c* = c/c_bulk)  collapses the problem to
two dimensionless groups:

    c*'' = Da c*,   Da = k L^2 / D                 (Damkohler number)
    c*'(0) = Sh c*(0),  Sh = k_s L / D             (dimensionless surface rate)
    c*(1) = 1

The observable is the electrode current density

    j = n F k_s c(0)  ~  Sh * c*(0)   (in dimensionless units).

A sweep of Sh (i.e. of overpotential) traces a polarization curve j(eta).
This module provides the closed-form solution used to validate the numerical
and ML solvers.
"""

import numpy as np

# --- physical constants ---
F = 96485.0      # C/mol
R = 8.314        # J/mol/K
T = 298.15       # K


def analytic_profile(x_star, Da, Sh):
    """Closed-form c*(x*) for the dimensionless BVP.

    c*(x) = A e^{m x} + B e^{-m x},  m = sqrt(Da),
    with A, B fixed by the two boundary conditions.
    """
    m = np.sqrt(Da)
    # A (m - Sh) = B (m + Sh)  ->  A = r B,  r = (m + Sh)/(m - Sh)
    # avoid the m == Sh removable singularity by solving the 2x2 system directly
    # unknowns [A, B]:
    #   row1 (BC at 0):  m A - m B - Sh A - Sh B = 0
    #   row2 (BC at 1):  e^{m} A + e^{-m} B = 1
    M = np.array([[m - Sh, -(m + Sh)],
                  [np.exp(m), np.exp(-m)]])
    rhs = np.array([0.0, 1.0])
    A, B = np.linalg.solve(M, rhs)
    return A * np.exp(m * x_star) + B * np.exp(-m * x_star)


def analytic_surface_conc(Da, Sh):
    """c*(0): reactant concentration at the electrode surface."""
    return float(analytic_profile(np.array([0.0]), Da, Sh)[0])


def dimensionless_current(Da, Sh):
    """Dimensionless current density  ~ Sh * c*(0)."""
    return Sh * analytic_surface_conc(Da, Sh)


def ks_from_overpotential(eta, k0=1e-5, alpha=0.5):
    """Butler-Volmer / Tafel surface rate constant [m/s].

    eta is the cathodic overpotential magnitude (V, >= 0)."""
    return k0 * np.exp(alpha * F * eta / (R * T))


def sh_from_overpotential(eta, L, D, k0=1e-5, alpha=0.5):
    """Map an overpotential to the dimensionless surface rate Sh."""
    return ks_from_overpotential(eta, k0, alpha) * L / D
