"""Onsager's solution of the square-lattice Ising model (thermodynamic limit).

L. Onsager, Phys. Rev. 65, 117 (1944); C. N. Yang, Phys. Rev. 85, 808 (1952).
All quantities are per site with ``J = k_B = 1``.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, special

__all__ = [
    "BETA_C",
    "T_C",
    "free_energy",
    "energy",
    "specific_heat",
    "magnetization",
    "heat_capacity_amplitude",
]

BETA_C = 0.5 * np.log1p(np.sqrt(2.0))
"""Critical coupling ``K_c = ln(1 + sqrt 2) / 2``."""

T_C = 1.0 / BETA_C
"""Critical temperature ``2 / ln(1 + sqrt 2) = 2.269185...``."""


def _as_beta(T):
    T = np.asarray(T, dtype=np.float64)
    if np.any(T <= 0):
        raise ValueError("temperatures must be positive")
    return 1.0 / T


def free_energy(T):
    """Free energy per site ``f(T)``."""
    beta = np.atleast_1d(_as_beta(T))
    out = np.empty_like(beta)
    for idx, b in enumerate(beta):
        k = 1.0 / np.sinh(2.0 * b) ** 2
        c2 = np.cosh(2.0 * b) ** 2

        def integrand(theta, k=k, c2=c2):
            return np.log(c2 + np.sqrt(1.0 + k * k - 2.0 * k * np.cos(2.0 * theta)) / k)

        val, _ = integrate.quad(integrand, 0.0, np.pi, limit=200, points=[np.pi / 2])
        out[idx] = -(0.5 * np.log(2.0) + val / (2.0 * np.pi)) / b
    return out if np.ndim(T) else float(out[0])


def _elliptic(beta):
    """``K(kappa)``, ``E(kappa)`` and ``a K(kappa)`` with ``a = 2 tanh^2 2K - 1``.

    ``1 - kappa^2 = a^2`` vanishes at ``K_c``, where ``K(kappa)`` diverges.  It is
    formed from ``a`` because ``1 - kappa^2`` itself cancels; ``a K(kappa) -> 0``.
    """
    t, sech = np.tanh(2.0 * beta), 1.0 / np.cosh(2.0 * beta)
    a = (t - sech) * (t + sech)
    k1 = special.ellipkm1(a * a)
    with np.errstate(invalid="ignore"):
        ak1 = np.where(a == 0.0, 0.0, a * k1)
    return k1, special.ellipe(1.0 - a * a), ak1


def energy(T):
    """Internal energy per site ``u = -coth 2K [1 + (2/pi)(2 tanh^2 2K - 1) K(kappa)]``."""
    beta = _as_beta(T)
    _, _, ak1 = _elliptic(beta)
    return -1.0 / np.tanh(2.0 * beta) * (1.0 + 2.0 / np.pi * ak1)


def specific_heat(T):
    """Specific heat per site ``c = -K^2 du/dK``; diverges logarithmically at ``T_C``.

    Obtained by differentiating :func:`energy` analytically, which gives
    ``c = (4/pi) (K coth 2K)^2 {K(kappa) - E(kappa) - sech^2 2K [pi/2
    + (2 tanh^2 2K - 1) K(kappa)]}`` with the complete elliptic integrals of modulus
    ``kappa = 2 sinh 2K / cosh^2 2K``.  At the float ``T_C`` the result is large or
    ``inf``, set by the rounding of ``T_C``.
    """
    beta = _as_beta(T)
    k1, e1, ak1 = _elliptic(beta)
    sech2 = np.cosh(2.0 * beta) ** -2
    bracket = k1 - e1 - sech2 * (np.pi / 2.0 + ak1)
    return 4.0 / np.pi * (beta / np.tanh(2.0 * beta)) ** 2 * bracket


def magnetization(T):
    """Spontaneous magnetisation ``(1 - sinh^-4 2K)^(1/8)`` below ``T_C``, else 0."""
    beta = _as_beta(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = 1.0 - np.sinh(2.0 * beta) ** -4
    return np.where(beta > BETA_C, np.clip(inner, 0.0, None) ** 0.125, 0.0)


def heat_capacity_amplitude() -> float:
    """Amplitude ``A`` of the finite-size peak ``c_max(L) ~ A ln L`` on the torus.

    Ferdinand & Fisher, Phys. Rev. 185, 832 (1969): ``A = 8 K_c^2 / pi``.
    """
    return 8.0 * BETA_C**2 / np.pi
