"""Compiled kernels for the frustrated J1-J2 Ising model on the square lattice.

    H = J1 sum_<ij> s_i s_j + J2 sum_<<ij>> s_i s_j = J1 A + J2 B,    s_i in {-1, +1},

with nearest-neighbour bonds ``<ij>`` (table ``nbr``) and diagonal
next-nearest-neighbour bonds ``<<ij>>`` (table ``nbr2``), four of each per site.
Note the ``+J`` sign: ``J1 < 0`` is ferromagnetic.  The kernels track the two
integer bond sums ``A`` and ``B``, the magnetisation ``M = sum_i s_i`` and the
stripe magnetisations ``Mx = sum_i (-1)^x_i s_i``, ``My = sum_i (-1)^y_i s_i``
exactly (``px``, ``py`` hold the signs), so the energy never accumulates
rounding error and runs can be reweighted in ``beta`` and in ``J2 / |J1|``.

Flipping ``s_i`` changes ``A`` by ``-2 a`` and ``B`` by ``-2 b`` with the
aligned local sums ``a = s_i sum_<j> s_j`` and ``b = s_i sum_<<j>> s_j``, both
in ``{-4, -2, 0, 2, 4}``, hence ``dE = -2 (J1 a + J2 b)``.  The acceptance and
heat-bath tables are ``9 x 9`` arrays indexed by ``(sum + 4)``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .common import HEATBATH, METROPOLIS, METROPOLIS_RANDOM, randbelow


@njit(cache=True)
def bond_sum(s, bonds):
    """``sum_b s_i s_j`` over a bond list (``A`` for ``nbr`` bonds, ``B`` for diagonals)."""
    total = 0
    for b in range(bonds.shape[0]):
        total += s[bonds[b, 0]] * s[bonds[b, 1]]
    return total


@njit(cache=True)
def magnetizations(s, px, py):
    """``(M, Mx, My)`` of a configuration."""
    m = 0
    mx = 0
    my = 0
    for i in range(s.shape[0]):
        m += s[i]
        mx += px[i] * s[i]
        my += py[i] * s[i]
    return m, mx, my


@njit(cache=True)
def metropolis_table(beta, j1, j2):
    """Acceptance ``min(1, exp(-beta dE))`` indexed by ``[a + 4, b + 4]`` (aligned sums)."""
    table = np.empty((9, 9))
    for a in range(-4, 5):
        for b in range(-4, 5):
            d_e = -2.0 * (j1 * a + j2 * b)
            table[a + 4, b + 4] = 1.0 if d_e <= 0.0 else np.exp(-beta * d_e)
    return table


@njit(cache=True)
def heatbath_table(beta, j1, j2):
    """``P(s_i = +1)`` indexed by ``[h1 + 4, h2 + 4]`` (plain local sums).

    The local energy is ``s_i (J1 h1 + J2 h2)``, so
    ``P(+1) = 1 / (1 + exp(2 beta (J1 h1 + J2 h2)))``.
    """
    table = np.empty((9, 9))
    for h1 in range(-4, 5):
        for h2 in range(-4, 5):
            table[h1 + 4, h2 + 4] = 1.0 / (1.0 + np.exp(2.0 * beta * (j1 * h1 + j2 * h2)))
    return table


@njit(cache=True)
def metropolis_sweep(s, nbr, nbr2, px, py, table, rng, random_order):
    n = s.shape[0]
    d_a = 0
    d_b = 0
    d_m = 0
    d_mx = 0
    d_my = 0
    accepted = 0
    for step in range(n):
        i = randbelow(rng, n) if random_order else step
        si = s[i]
        h1 = 0
        h2 = 0
        for k in range(4):
            h1 += s[nbr[i, k]]
            h2 += s[nbr2[i, k]]
        a = si * h1
        b = si * h2
        p = table[a + 4, b + 4]
        if p >= 1.0 or rng.random() < p:
            s[i] = -si
            d_a -= 2 * a
            d_b -= 2 * b
            d_m -= 2 * si
            d_mx -= 2 * si * px[i]
            d_my -= 2 * si * py[i]
            accepted += 1
    return d_a, d_b, d_m, d_mx, d_my, accepted


@njit(cache=True)
def heatbath_sweep(s, nbr, nbr2, px, py, p_up, rng):
    n = s.shape[0]
    d_a = 0
    d_b = 0
    d_m = 0
    d_mx = 0
    d_my = 0
    for i in range(n):
        h1 = 0
        h2 = 0
        for k in range(4):
            h1 += s[nbr[i, k]]
            h2 += s[nbr2[i, k]]
        new = 1 if rng.random() < p_up[h1 + 4, h2 + 4] else -1
        old = s[i]
        if new != old:
            d_a -= 2 * old * h1
            d_b -= 2 * old * h2
            d_m += 2 * new
            d_mx += 2 * new * px[i]
            d_my += 2 * new * py[i]
            s[i] = new
    return d_a, d_b, d_m, d_mx, d_my


@njit(cache=True)
def run(
    s,
    nbr,
    nbr2,
    px,
    py,
    beta,
    j1,
    j2,
    rng,
    schedule,
    n_meas,
    a,
    b,
    m,
    mx,
    my,
    a_out,
    b_out,
    m_out,
    mx_out,
    my_out,
    aux_out,
):
    """Execute ``schedule`` ``n_meas`` times, recording ``A, B, M, Mx, My`` after each.

    Returns the updated ``(A, B, M, Mx, My)``.
    """
    table = metropolis_table(beta, j1, j2)
    p_up = heatbath_table(beta, j1, j2)
    for meas in range(n_meas):
        accepted = 0
        for row in range(schedule.shape[0]):
            code = schedule[row, 0]
            for _ in range(schedule[row, 1]):
                if code == METROPOLIS or code == METROPOLIS_RANDOM:
                    d_a, d_b, d_m, d_mx, d_my, acc = metropolis_sweep(
                        s, nbr, nbr2, px, py, table, rng, code == METROPOLIS_RANDOM
                    )
                    accepted += acc
                elif code == HEATBATH:
                    # heat-bath changes are not Metropolis acceptances (see AUX_ACCEPTED)
                    d_a, d_b, d_m, d_mx, d_my = heatbath_sweep(s, nbr, nbr2, px, py, p_up, rng)
                else:
                    continue
                a += d_a
                b += d_b
                m += d_m
                mx += d_mx
                my += d_my
        a_out[meas] = a
        b_out[meas] = b
        m_out[meas] = m
        mx_out[meas] = mx
        my_out[meas] = my
        aux_out[meas, 0] = accepted
    return a, b, m, mx, my
