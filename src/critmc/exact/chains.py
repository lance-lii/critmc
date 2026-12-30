"""Exact transfer-operator solutions of periodic O(n) chains.

For a ring of ``N`` spins with ``H = -sum_i S_i . S_{i+1}`` the partition
function is ``Z = sum_l d_l lambda_l^N`` where the transfer operator
``exp(beta S . S')`` is diagonalised by

* XY (n = 2):        Fourier modes, ``lambda_m = 2 pi I_m(beta)``, ``d_m = 1``;
* Heisenberg (n = 3): spherical harmonics (Funk-Hecke),
  ``lambda_l = 4 pi i_l(beta)``, ``d_l = 2l + 1``,

with ``I_m`` the modified Bessel function and ``i_l`` its spherical variant.
These give exact references for the continuous-spin kernels at any ``N``.
"""

from __future__ import annotations

import numpy as np
from scipy import special

__all__ = ["on_ring_energy", "on_ring_specific_heat"]


def _spherical_ive(l, beta: float):
    """``i_l(beta) exp(-|beta|)``; the unscaled function overflows near ``beta = 700``."""
    if beta == 0:
        return np.where(l == 0, 1.0, 0.0)
    x = abs(beta)
    return np.sqrt(np.pi / 2) / np.sqrt(x) * special.ive(l + 0.5, x) * np.sign(beta) ** l


def _spectrum(beta: float, n: int, l_max: int):
    """Scaled eigenvalues, their first two beta-derivatives and degeneracies.

    A common factor ``exp(|beta|)`` is removed from every eigenvalue; it cancels
    in all normalised averages.
    """
    if n == 2:
        m = np.arange(-l_max, l_max + 1)
        lam = special.ive(m, beta)
        # I_m' = (I_{m-1} + I_{m+1}) / 2,  I_m'' = (I_{m-2} + 2 I_m + I_{m+2}) / 4
        d1 = 0.5 * (special.ive(m - 1, beta) + special.ive(m + 1, beta))
        d2 = 0.25 * (special.ive(m - 2, beta) + 2 * lam + special.ive(m + 2, beta))
        deg = np.ones_like(lam)
    elif n == 3:
        l = np.arange(0, l_max + 1)
        lam = _spherical_ive(l, beta)
        lo1, lo2 = _spherical_ive(abs(l - 1), beta), _spherical_ive(abs(l - 2), beta)
        up1, up2 = _spherical_ive(l + 1, beta), _spherical_ive(l + 2, beta)
        # i_l' = (l i_{l-1} + (l + 1) i_{l+1}) / (2l + 1), applied twice for i_l''; the
        # orders below zero have zero weight
        d1 = (l * lo1 + (l + 1) * up1) / (2 * l + 1)
        d2 = (
            l * (l - 1) / (2 * l - 1) * lo2
            + (l**2 / (2 * l - 1) + (l + 1) ** 2 / (2 * l + 3)) * lam
            + (l + 1) * (l + 2) / (2 * l + 3) * up2
        ) / (2 * l + 1)
        deg = 2.0 * l + 1.0
    else:
        raise ValueError("only n = 2 (XY) and n = 3 (Heisenberg) are supported")
    return lam, d1, d2, deg


def _moments(beta: float, n_sites: int, n: int, l_max: int | None, growth: float = 1.0):
    if l_max is None:
        # (lambda_l / lambda_0)^N falls like exp(-N l^2 / (2 beta)) at large beta
        l_max = max(60, int(np.ceil(10.0 * np.sqrt(abs(beta) / n_sites))))
    lam, d1, d2, deg = _spectrum(beta, n, l_max)
    lead = lam.max()
    r = lam / lead
    w = deg * r**n_sites
    z = np.sum(w)
    # at beta < 0 the terms of an odd ring alternate in sign and cancel. That enlarges the
    # rounding error, which the caller's formula multiplies by ``growth``
    if np.finfo(float).eps * growth * (np.sum(np.abs(w)) - z) > 1e-6 * z:
        raise ValueError(
            f"the eigenvalue sum of a ring with an odd number of sites ({n_sites}) cancels "
            f"at beta = {beta:g}: too few digits are left"
        )
    # d/dbeta lambda^N = N lambda^(N-1) lambda' and
    # d^2/dbeta^2 lambda^N = N lambda^(N-2) [(N-1) lambda'^2 + lambda lambda''],
    # without dividing by the high orders that underflow to 0 at small beta
    d1, d2 = d1 / lead, d2 / lead
    first = np.sum(deg * n_sites * r ** (n_sites - 1) * d1) / z
    second = np.sum(deg * n_sites * r ** (n_sites - 2) * ((n_sites - 1) * d1**2 + r * d2)) / z
    return first, second


def on_ring_energy(beta: float, n_sites: int, n: int, l_max: int | None = None) -> float:
    """Exact ``<E>/N`` of a periodic ring of ``n_sites`` O(n) spins.

    ``l_max`` is the highest order summed; by default it grows with ``beta`` so
    that the sum is converged.

    Raises ``ValueError`` for an odd ring at a ``beta`` so negative that the sum
    cancels to rounding error, about -16 for 3 sites and further out for longer rings.
    """
    if n_sites < 3:
        raise ValueError("ring needs at least 3 sites")
    first, _ = _moments(float(beta), n_sites, n, l_max)
    return -first / n_sites


def on_ring_specific_heat(beta: float, n_sites: int, n: int, l_max: int | None = None) -> float:
    """Exact specific heat per site ``beta^2 (<E^2> - <E>^2) / N`` of the ring.

    Odd rings at negative ``beta`` are refused as in :func:`on_ring_energy`, but
    earlier: from about -12 for 3 sites.
    """
    if n_sites < 3:
        raise ValueError("ring needs at least 3 sites")
    # the variance is N / beta^2 or so, out of terms of order N^2
    first, second = _moments(float(beta), n_sites, n, l_max, growth=beta**2 * n_sites)
    return beta**2 * (second - first**2) / n_sites
