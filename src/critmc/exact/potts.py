"""Exact results for the square-lattice q-state Potts model.

* Critical point from self-duality: ``beta_c = ln(1 + sqrt q)``.
* Energy per site at ``beta_c``: ``e_c = -(1 + 1/sqrt q)`` (for ``q > 4`` this is
  the mean of the ordered and disordered energies).
* Latent heat for ``q > 4`` [R. J. Baxter, J. Phys. C 6, L445 (1973)]:
  ``Delta e = 2 (1 + 1/sqrt q) tanh(theta/2) prod_{n>=1} tanh^2(n theta)``
  with ``2 cosh theta = sqrt q``.
* Order-disorder interface tension for ``q > 4`` [C. Borgs and W. Janke,
  J. Phys. I France 2, 2011 (1992)]: ``2 sigma_od = 1/xi_d``, the inverse
  correlation length of the disordered phase at ``beta_c`` [E. Buffenoir and
  S. Wallon, J. Phys. A 26, 3045 (1993)]:
  ``1/xi_d = 4 sum_{n>=0} ln((1 + w_n)/(1 - w_n))`` with
  ``w_n = 1/(sqrt 2 cosh((n + 1/2) pi^2 / (2 v)))`` and ``v = theta/2``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "beta_c",
    "critical_energy",
    "disordered_correlation_length",
    "interface_tension",
    "latent_heat",
    "phase_energies",
]


def beta_c(q: int) -> float:
    return float(np.log1p(np.sqrt(q)))


def critical_energy(q: int) -> float:
    """Energy per site at the transition (ferromagnet, two bonds per site)."""
    return -(1.0 + 1.0 / np.sqrt(q))


def latent_heat(q: int, n_terms: int = 200) -> float:
    """Latent heat per site; zero for the continuous transitions ``q <= 4``."""
    if q <= 4:
        return 0.0
    theta = np.arccosh(np.sqrt(q) / 2.0)
    n = np.arange(1, n_terms + 1)
    prod = np.prod(np.tanh(n * theta) ** 2)
    return float(2.0 * (1.0 + 1.0 / np.sqrt(q)) * np.tanh(theta / 2.0) * prod)


def phase_energies(q: int) -> tuple[float, float]:
    """``(e_ordered, e_disordered)`` coexisting at ``beta_c``."""
    ec = critical_energy(q)
    half = 0.5 * latent_heat(q)
    return ec - half, ec + half


def interface_tension(q: int, n_terms: int = 50) -> float:
    """Reduced order-disorder interface tension ``2 sigma_od`` at ``beta_c`` for ``q > 4``.

    This is the quantity a multicanonical simulation measures as
    ``ln(P_max/P_min)/L``. Janke notes it is rigorously an upper bound, exact if
    the disordered phase wets the order-order interface completely.
    """
    if q <= 4:
        raise ValueError("the transition is first order only for q > 4")
    v = 0.5 * np.arccosh(np.sqrt(q) / 2.0)
    n = np.arange(n_terms)
    w = 1.0 / (np.sqrt(2.0) * np.cosh((n + 0.5) * np.pi**2 / (2.0 * v)))
    return float(4.0 * np.sum(np.log1p(w) - np.log1p(-w)))


def disordered_correlation_length(q: int) -> float:
    """Correlation length ``xi_d`` of the disordered phase at ``beta_c`` (``q > 4``)."""
    return 1.0 / interface_tension(q)
