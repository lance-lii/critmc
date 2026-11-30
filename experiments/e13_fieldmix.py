"""E13 field mixing: generalized field-mixing analysis of the E13 J1-J2 chains.

A sibling of ``e13_j1j2.py``.  It reads the same run directories through e13's config and
chain loaders and implements, as far as the paper specifies it, the generalized
field-mixing construction of Sun & Fan, arXiv:2605.25946 [PRB 114, L080406]::

    python experiments/e13_fieldmix.py CONFIG.json [--out DIR] [--T T ...] [--no-plots]
    python experiments/e13_fieldmix.py RUN [RUN ...] [--name NAME] [--only g=0.56,L=128]

It writes ``fieldmix.json``, ``fieldmix.md`` and (unless ``--no-plots``)
``e13_<name>_fieldmix_g<g>_T<T>.png`` to the run directory.  ``e13_j1j2.py``, its chain
files and its ``analysis.json`` are left as they are.

Several runs (configs or run directories) are combined as in ``e13_j1j2.py analyze``: every
chain is checked against the config of its own run, the chains of all runs with the same
(g, L) form one MBAR group (chains at the same T from different runs are both used), and the
results go to ``<out>/<NAME>/`` (``--name``, default the run names joined by ``+``), where
``fieldmix.md`` lists the runs and chains of every group.  ``--only g=0.56,L=128``, ``--g``
and ``--L`` select (g, L) groups; the output files then carry the selection in their names.
The chains of one (g, L) are loaded when that group is analysed and freed afterwards; the
log reports the peak resident memory of each group.

Definitions (from the paper).  ``H = J1 A + J2 B`` with ``J1 = -1`` and ``J2 = g |J1|``.  The
chains record the nearest- and next-nearest-neighbour bond sums A and B of every
measurement.  The intensive operators are ``E1 = A/N`` and ``E2 = B/N`` (``N = L^2``), the mixed
operator is ``Q = (E2 - s E1) / (1 - r s)``, ``Q~ = Q - <Q>``, and the cumulant is
``U_Q = 1 - <Q~^4> / (3 <Q~^2>^2)`` (eq. 6).  The factor ``1/(1 - r s)`` only rescales Q, so it
drops out of U_Q, out of the condition ``<Q~^3> = 0``, and out of the shape of P(Q~) on bins
measured in units of the std of Q~.  **We set r = 0**, i.e. ``Q = E2 - s E1``.  The reported s is
the paper's s; the Q~ axis in fieldmix.json is Q~(r = 0) (for another r, multiply by
``1/(1 - r s*)``).

Reweighting.  For each (g, L), all chains (different T, same g) are first combined by MBAR in
beta with the existing :class:`critmc.reweight.MultiHistogram`.  As in ``e13_j1j2.py analyze``,
each chain is weighted by its statistical inefficiency 2 tau_int(E).  The MBAR weight of a
sample at any target state is ``exp(-u_target(x)) / D(E(x))``, and D depends only on the
sampled states.  Moving from g to g' at fixed beta therefore multiplies the weights at
(beta, g) by ``exp(-beta (J2' - J2) B)``.  This is exact, so the single-chain fallback is not
needed.

Pseudotransition point.  The paper asks for a "maximally symmetric" P_L(Q~) but does not
define the symmetry measure.  **This operational definition is ours:**

1. For given s, ``g_c(s)`` is a root of the third central moment, ``<Q~^3>(g') = 0``, searched
   in ``[g - G, g + G]`` (``--g-search``, default G = 0.05).  When there are several roots, the
   one nearest the simulated g is used.
2. ``s*`` minimises the histogram asymmetry ``D(s) = sum_bins |P(Q~) - P(-Q~)| dQ`` at
   ``(s, g_c(s))``.  The bins are symmetric about Q~ = 0 (one bin is centred on 0) and their
   width is a fixed fraction ``--bin-frac`` (default 0.1) of the std of Q~.  D lies in
   [0, 2] (0 for a mirror-symmetric histogram).  The minimum is found by a scan over
   ``--s-range`` (``--s-grid`` points), refined by a bounded Brent search between the
   neighbours of the best grid point.
3. At ``(s*, g_c(s*))`` we report U_Q, g_c(L), s*(L), D and P_L(Q~) on the same bins.

As a cross-check, the plain skewness-zero point at ``s = 0`` (``Q = E2``) is also reported:
``g_c(s=0)``, ``U_Q(s=0)`` and ``D(0)``.

Errors come from a delete-one-block jackknife (``--blocks`` blocks per chain, cut as in
``e13_j1j2.py``) that repeats everything: MBAR, root finding and the s search.  Each
replicate searches s on a 9-point grid spanning +-2 grid steps around the full-data s*, and
g near the full-data g_c, so that it follows the same minimum.  s* is the arg-min of a noisy,
non-smooth function.  Like the arg-max statistics of e13, its jackknife error is only a
rough guide: check it against another ``--bin-frac``.  Values are the full-data estimates
with jackknife errors.  Unlike e13 we do not use the bias-corrected jackknife value
``n f - (n - 1) mean``: for these non-smooth statistics it gave D < 0, D > 2 and s* outside
the scanned range on the smoke data.  P(Q~) is the full-data histogram with jackknife errors per
bin; each replicate is evaluated at its own (s, g_c) and centred on its own <Q>.

Reweighting in g is only reliable for small shifts.  ``ess_fraction`` is the Kish effective
sample size at (T, g_c) divided by the one at (T, g) of the simulated chains, i.e. the part
of the effective sample that the shift in g keeps.  For a single chain at T this is the usual ESS/N; with
several chains it can exceed 1, because the shift may balance the chains' weights.  The flags are:

* ``low_ess``: ess_fraction < ``--ess-min`` (default 0.05);
* ``outside_g_window``: |g_c - g| > ``--g-window`` (default 0.01);
* ``s_at_edge``: s* is at an end of the scanned range;
* ``no_root``: <Q~^3> has no zero in the search window;
* ``T_outside_runs``: T lies outside the simulated temperatures;
* ``replicate_failures``: some jackknife replicates found no solution (errors are then NaN);
* ``bins_below_quantum``: the bin width is below the spacing 4/N of the attainable E2 values
  (tiny L only), so D mostly measures the lattice of Q values; use a larger ``--bin-frac``;
* ``partial``: some chains are unfinished or unused.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from math import comb
from pathlib import Path

import e13_j1j2 as e13
import numpy as np
from common import banner
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp

import critmc
from critmc.fss import _jackknife
from critmc.reweight import MultiHistogram

NAME = "e13_fieldmix"
POWERS = [(i, k - i) for k in range(4) for i in range(k + 1)]  # (power of dE1, power of dE2)
_POS = {p: n for n, p in enumerate(POWERS)}
POINT_KEYS = ("U_Q", "D", "skewness", "sigma_Q", "mean_Q", "ess_fraction")
MIX_KEYS = ("s", "g_c", *POINT_KEYS)
S0_KEYS = ("g_c", *POINT_KEYS)


@dataclass(frozen=True)
class Options:
    s_range: tuple[float, float] = (-2.0, 2.0)
    s_grid: int = 81
    bin_frac: float = 0.1
    g_search: float = 0.05
    g_window: float = 0.01
    ess_min: float = 0.05
    blocks: int = 32


def _dot(x, y) -> float:
    """``x @ y`` of 1-d arrays without BLAS, whose threads stall on a loaded machine."""
    return float(np.sum(x * y))


def group_pairs(a, b):
    """Distinct ``(A, B)`` pairs: the pair index of every sample and the A, B of each pair."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("A and B must be 1-d arrays of equal length")
    order = np.lexsort((b, a))
    sa, sb = a[order], b[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (sa[1:] != sa[:-1]) | (sb[1:] != sb[:-1])
    inverse = np.empty(len(order), dtype=np.intp)
    inverse[order] = np.cumsum(first) - 1
    return inverse, sa[first].astype(np.float64), sb[first].astype(np.float64)


# ---------------------------------------------------------------------------
# one ensemble at fixed beta, reweightable in g
# ---------------------------------------------------------------------------
class MixEnsemble:
    """Distinct (A, B) pairs of one ensemble and their weights at fixed beta.

    ``log_w1[u]`` and ``log_w2[u]`` are, up to a common constant, ``ln sum w_n`` and
    ``ln sum w_n^2`` over the samples n with pair u, where w_n are the MBAR weights at
    (beta, g) of the simulated g.  A move to g' multiplies w_n by
    ``exp(-beta (g' - g) |J1| B_n)``.  Moments are taken about the means at (beta, g).
    """

    def __init__(self, a, b, log_w1, log_w2, *, n_sites, beta, g, J1, n_samples, opts: Options):
        self.n_sites = int(n_sites)
        self.beta, self.g, self.J1 = float(beta), float(g), float(J1)
        self.n_samples = int(n_samples)
        self.opts = opts
        self.b = np.asarray(b, dtype=np.float64)
        self.log_w1 = np.asarray(log_w1, dtype=np.float64)
        self.log_w2 = np.asarray(log_w2, dtype=np.float64)
        e1 = np.asarray(a, dtype=np.float64) / self.n_sites
        e2 = self.b / self.n_sites
        w = self.weights(self.g)
        self.c1, self.c2 = _dot(w, e1), _dot(w, e2)
        self.d1, self.d2 = e1 - self.c1, e2 - self.c2
        self.ess_ref = self.ess(self.g)
        self._grid = None

    def _shift(self, g: float) -> np.ndarray:
        return self.beta * (g - self.g) * abs(self.J1) * self.b

    def weights(self, g: float) -> np.ndarray:
        lw = self.log_w1 - self._shift(g)
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def ess(self, g: float) -> float:
        """Kish effective sample size of the per-sample weights at g."""
        sh = self._shift(g)
        return float(np.exp(2 * logsumexp(self.log_w1 - sh) - logsumexp(self.log_w2 - 2 * sh)))

    def q(self, s: float) -> np.ndarray:
        """``Q - <Q>_g`` of every pair (r = 0)."""
        return self.d2 - s * self.d1

    def central(self, s: float, g: float):
        """Weights at g, ``Q~`` and the central moments ``mu2, mu3, mu4`` of Q at (s, g)."""
        w = self.weights(g)
        y = self.q(s)
        m = _dot(w, y)
        yc = y - m
        y2 = yc * yc
        return w, yc, m, _dot(w, y2), _dot(w, y2 * yc), _dot(w, y2 * y2)

    def skewness(self, s: float, g: float) -> float:
        _, _, _, mu2, mu3, _ = self.central(s, g)
        return mu3 / mu2**1.5 if mu2 > 0 else np.nan

    @property
    def grid(self):
        """The g' grid of the root search and the raw moments ``<d1^i d2^j>`` (i + j <= 3) on it."""
        if self._grid is None:
            w = self.weights(self.g)
            sd_b = np.sqrt(max(_dot(w, (self.b - _dot(w, self.b)) ** 2), 0.0))
            # ~ a quarter of the shift that changes the log-weights by 1 across one std of B
            step = 0.25 / max(self.beta * abs(self.J1) * sd_b, 1e-300)
            half = self.opts.g_search
            n = int(np.clip(np.ceil(2 * half / step) + 1, 41, 401))
            gs = np.linspace(self.g - half, self.g + half, n)
            x = np.array([self.d1**i * self.d2**j for i, j in POWERS])
            self._grid = (gs, np.array([np.sum(x * self.weights(v), axis=1) for v in gs]))
        return self._grid

    def _grid_skewness(self, s: float):
        gs, raw = self.grid

        def mom(k):  # <y^k>, y = d2 - s d1
            return sum(comb(k, i) * (-s) ** i * raw[:, _POS[(i, k - i)]] for i in range(k + 1))

        y1, y2, y3 = mom(1), mom(2), mom(3)
        mu2 = y2 - y1 * y1
        mu3 = y3 - 3 * y1 * y2 + 2 * y1**3
        with np.errstate(invalid="ignore", divide="ignore"):
            return gs, mu3 / np.where(mu2 > 0, mu2, np.nan) ** 1.5

    def solve_g(self, s: float, near: float | None = None) -> float | None:
        """The root of ``<Q~^3>(g') = 0`` in the search window nearest ``near`` (default g)."""
        near = self.g if near is None else near
        gs, sk = self._grid_skewness(s)
        ok = np.isfinite(sk[:-1]) & np.isfinite(sk[1:]) & (np.sign(sk[:-1]) != np.sign(sk[1:]))
        cells = np.flatnonzero(ok)
        order = cells[np.argsort(np.abs(0.5 * (gs[cells] + gs[cells + 1]) - near))]
        for i in order[:3]:  # the moment grid may disagree in sign with the direct evaluation
            a, b = gs[i], gs[i + 1]
            fa, fb = self.skewness(s, a), self.skewness(s, b)
            if np.isfinite(fa) and np.isfinite(fb) and np.sign(fa) != np.sign(fb):
                return float(brentq(lambda x: self.skewness(s, x), a, b, xtol=1e-13))
        return None

    def histogram(self, s: float, g: float, width: float | None = None, half: int | None = None):
        """Bin masses of Q~ on bins centred on ``j * width``, ``j = -half..half``.

        By default ``width = bin_frac * std(Q~)`` and ``half`` covers all the data.
        """
        w, yc, _, mu2, _, _ = self.central(s, g)
        if width is None:
            width = self.opts.bin_frac * np.sqrt(mu2)
        if not width > 0:
            return width, 0, np.full(1, np.nan)
        j = np.rint(yc / width).astype(np.int64)
        if half is None:
            half = int(np.abs(j).max())
        inside = np.abs(j) <= half
        mass = np.bincount(j[inside] + half, weights=w[inside], minlength=2 * half + 1)
        return float(width), half, mass

    def asymmetry(self, s: float, g: float) -> float:
        """``D = sum_bins |P(Q~) - P(-Q~)| dQ`` (bins symmetric about 0)."""
        _, _, mass = self.histogram(s, g)
        return float(np.abs(mass - mass[::-1]).sum())

    def point(self, s: float, g: float) -> dict:
        """All estimates at ``(s, g)``."""
        _, _, m, mu2, mu3, mu4 = self.central(s, g)
        ess = self.ess(g)
        return {
            "s": float(s),
            "g_c": float(g),
            "U_Q": 1.0 - mu4 / (3.0 * mu2 * mu2) if mu2 > 0 else np.nan,
            "D": self.asymmetry(s, g),
            "skewness": mu3 / mu2**1.5 if mu2 > 0 else np.nan,
            "sigma_Q": float(np.sqrt(max(mu2, 0.0))),
            "mean_Q": m + self.c2 - s * self.c1,
            "ess": ess,
            "ess_fraction": ess / self.ess_ref,
            "ess_over_n": ess / self.n_samples,
        }


def search(ens: MixEnsemble, around: tuple[float, float] | None = None):
    """``(s*, g_c(s*))`` minimising D(s), and the scanned ``D(s)`` curve.

    ``around = (s, g)``: a replicate search on 9 points within +-2 grid steps of s, taking
    the roots nearest g.  Returns ``(None, curve)`` if no s of the scan has a root.
    """
    s_lo, s_hi = ens.opts.s_range
    step = (s_hi - s_lo) / (ens.opts.s_grid - 1)
    if around is None:
        s_vals, near = np.linspace(s_lo, s_hi, ens.opts.s_grid), None
    else:
        s_vals = np.linspace(max(s_lo, around[0] - 2 * step), min(s_hi, around[0] + 2 * step), 9)
        near = around[1]
    roots = [ens.solve_g(s, near) for s in s_vals]
    d = np.array([np.nan if g is None else ens.asymmetry(s, g) for s, g in zip(s_vals, roots)])
    curve = {"s": s_vals, "g_c": np.array([np.nan if g is None else g for g in roots]), "D": d}
    if not np.isfinite(d).any():
        return None, curve
    i = int(np.nanargmin(d))
    best = (float(s_vals[i]), roots[i], float(d[i]))
    lo, hi = s_vals[max(i - 1, 0)], s_vals[min(i + 1, len(s_vals) - 1)]

    def f(s):
        g = ens.solve_g(s, roots[i])
        return np.inf if g is None else ens.asymmetry(s, g)

    if hi > lo:
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 0.01 * step})
        if np.isfinite(r.fun) and r.fun < best[2]:
            best = (float(r.x), ens.solve_g(float(r.x), roots[i]), float(r.fun))
    return (best[0], best[1]), curve


def analyze_ensemble(ens: MixEnsemble) -> dict:
    """Full-data field-mixing analysis of one ensemble."""
    sol, curve = search(ens)
    mixed = None if sol is None else ens.point(*sol)
    if mixed is not None:
        s_lo, s_hi = ens.opts.s_range
        tol = 1e-6 * (s_hi - s_lo)
        mixed["s_at_edge"] = bool(min(mixed["s"] - s_lo, s_hi - mixed["s"]) < tol)
    g0 = ens.solve_g(0.0)
    hist = None
    if mixed is not None:
        width, half, mass = ens.histogram(mixed["s"], mixed["g_c"])
        hist = {"width": width, "half": half, "mass": mass}
    s0 = None if g0 is None else ens.point(0.0, g0)
    return {"mixed": mixed, "s0": s0, "curve": curve, "hist": hist}


def _vector(mixed, s0, density) -> np.ndarray:
    a = [np.nan] * len(MIX_KEYS) if mixed is None else [mixed[k] for k in MIX_KEYS]
    b = [np.nan] * len(S0_KEYS) if s0 is None else [s0[k] for k in S0_KEYS]
    return np.concatenate([a, b, density]).astype(np.float64)


def replicate_vector(ens: MixEnsemble, full: dict) -> np.ndarray:
    """The estimates of a jackknife replicate, in the layout of :func:`_vector`."""
    fm, hist = full["mixed"], full["hist"]
    mixed, density = None, np.full(0 if hist is None else 2 * hist["half"] + 1, np.nan)
    if fm is not None:
        sol, _ = search(ens, around=(fm["s"], fm["g_c"]))
        if sol is not None:
            mixed = ens.point(*sol)
            _, _, mass = ens.histogram(*sol, width=hist["width"], half=hist["half"])
            density = mass / hist["width"]
    s0 = None
    if full["s0"] is not None:
        g0 = ens.solve_g(0.0, full["s0"]["g_c"])
        s0 = None if g0 is None else ens.point(0.0, g0)
    return _vector(mixed, s0, density)


# ---------------------------------------------------------------------------
# all chains of one (g, L): MBAR in beta, jackknife over blocks
# ---------------------------------------------------------------------------
class SizeEnsembles:
    """The chains of one (g, L) at temperatures ``1/betas``, combined by MBAR."""

    def __init__(self, a_runs, b_runs, betas, *, g, J1, n_sites, inefficiency=None, opts=None):
        self.opts = opts or Options()
        self.g, self.J1, self.n_sites = float(g), float(J1), int(n_sites)
        # A and B stay in the (integer) type they come in; only E and the pair index of
        # every sample are kept
        a_runs = [np.asarray(x) for x in a_runs]
        b_runs = [np.asarray(x) for x in b_runs]
        self.betas = np.asarray(betas, dtype=np.float64)
        self.inefficiency = None if inefficiency is None else np.asarray(inefficiency, float)
        self.energy = [self.J1 * a + self.g * abs(self.J1) * b for a, b in zip(a_runs, b_runs)]
        self.energy = [np.asarray(e, dtype=np.float64) for e in self.energy]
        self.inverse, self.a_u, self.b_u = group_pairs(
            np.concatenate(a_runs), np.concatenate(b_runs)
        )

    @property
    def n_pairs(self) -> int:
        return len(self.a_u)

    def mbar(self, keep) -> MultiHistogram:
        sel = (lambda x, i: x) if keep is None else (lambda x, i: x[keep[i]])
        energies = [sel(e, i) for i, e in enumerate(self.energy)]
        return MultiHistogram(energies, self.betas, None, self.inefficiency)

    def ensemble(self, mh: MultiHistogram, keep, beta: float) -> MixEnsemble:
        """The pairs of ``mh``'s samples with their MBAR weights at ``(beta, g)``."""
        idx = self.inverse if keep is None else self.inverse[np.concatenate(keep)]
        # per-sample ln w = c(E) - ln g_k; c depends on the pair only (E is a function of A, B)
        c = mh._sample_log_weights(beta) - mh.sample_logw
        inv_g = np.exp(mh.sample_logw)
        n1 = np.bincount(idx, weights=inv_g, minlength=self.n_pairs)
        n2 = np.bincount(idx, weights=inv_g * inv_g, minlength=self.n_pairs)
        c_u = np.zeros(self.n_pairs)
        c_u[idx] = c
        used = n1 > 0
        return MixEnsemble(
            self.a_u[used],
            self.b_u[used],
            c_u[used] + np.log(n1[used]),
            2 * c_u[used] + np.log(n2[used]),
            n_sites=self.n_sites,
            beta=beta,
            g=self.g,
            J1=self.J1,
            n_samples=len(idx),
            opts=self.opts,
        )

    def replicates(self):
        """``(keep, MultiHistogram)`` of every delete-one-block replicate (built one at a time)."""
        for blk in range(self.opts.blocks):
            keep = e13._block_masks(self.energy, self.opts.blocks, blk)
            yield keep, self.mbar(keep)

    def at_point(self, T: float, s: float, g: float) -> dict:
        """Jackknife estimates at a fixed ``(s, g')`` and temperature T (no search)."""

        def vec(mh, keep):
            p = self.ensemble(mh, keep, 1.0 / T).point(s, g)
            return [p[k] for k in POINT_KEYS]

        full = vec(self.mbar(None), None)
        reps = [vec(mh, keep) for keep, mh in self.replicates()]
        _, err = _jackknife(full, reps)
        out = {}
        for k, v, dv in zip(POINT_KEYS, full, err):
            out[k], out["d" + k] = float(v), float(dv)
        return out

    def analyze(self, temps) -> list[dict]:
        """Field-mixing records at each temperature of ``temps``."""
        temps = [float(t) for t in temps]
        mh = self.mbar(None)
        fulls = []
        for T in temps:
            ens = self.ensemble(mh, None, 1.0 / T)
            fulls.append((analyze_ensemble(ens), ens.n_samples, ens.ess_ref))
        del mh, ens  # only one MBAR ensemble is alive at a time
        reps = [[] for _ in temps]
        for keep, mh_r in self.replicates():
            for i, T in enumerate(temps):
                full = fulls[i][0]
                if full["mixed"] is None and full["s0"] is None:
                    continue
                reps[i].append(replicate_vector(self.ensemble(mh_r, keep, 1.0 / T), full))
            del keep, mh_r  # freed before the next replicate is built ...
            gc.collect()  # ... also if a root finder left it in a reference cycle
        return [self._record(T, *f, r) for T, f, r in zip(temps, fulls, reps)]

    def _record(self, T, full, n_samples, ess_ref, reps) -> dict:
        o = self.opts
        rec = {"T": T, "beta": 1.0 / T, "n_samples": n_samples, "n_pairs": self.n_pairs}
        rec["ess_ref"] = ess_ref
        hist = full["hist"]
        density = np.zeros(0) if hist is None else hist["mass"] / hist["width"]
        vec = _vector(full["mixed"], full["s0"], density)
        if reps:
            reps = np.asarray(reps)
            _, err = _jackknife(vec, reps)
        else:
            reps = np.zeros((0, len(vec)))
            err = np.full(len(vec), np.nan)
        n_mix = len(MIX_KEYS)
        for name, keys, sl, src in (
            ("mixed", MIX_KEYS, slice(0, n_mix), full["mixed"]),
            ("s0", S0_KEYS, slice(n_mix, n_mix + len(S0_KEYS)), full["s0"]),
        ):
            block = {"flags": [], "s": 0.0} if name == "s0" else {"flags": []}
            if src is None:
                block["flags"].append("no_root")
                block.update({k: None for k in keys} | {"d" + k: None for k in keys})
                rec[name] = block
                continue
            bad = int(np.sum(~np.isfinite(reps[:, sl]).all(axis=1)))
            dv = np.full(len(keys), np.nan) if bad else err[sl]
            for k, x, dx in zip(keys, vec[sl], dv):  # full-data values, jackknife errors
                block[k], block["d" + k] = float(x), float(dx)
            block["replicate_failures"] = bad
            block["full"] = {k: src[k] for k in src if k != "s_at_edge"}
            block["g_c_minus_g"] = src["g_c"] - self.g
            block["ess"], block["ess_over_n"] = src["ess"], src["ess_over_n"]
            if src["ess_fraction"] < o.ess_min:
                block["flags"].append("low_ess")
            if abs(src["g_c"] - self.g) > o.g_window:
                block["flags"].append("outside_g_window")
            if src.get("s_at_edge"):
                block["flags"].append("s_at_edge")
            if bad:
                block["flags"].append("replicate_failures")
            if name == "mixed" and hist is not None and hist["width"] * self.n_sites < 4.0:
                block["flags"].append("bins_below_quantum")
            rec[name] = block
        rec["D_curve"] = full["curve"]
        rec["histogram"] = None
        if hist is not None:
            half, width = hist["half"], hist["width"]
            q = np.arange(-half, half + 1) * width
            dp = err[n_mix + len(S0_KEYS) :]
            keep = density > 1e-8 * density.max()
            lo = int(min(np.flatnonzero(keep)[0], len(q) - 1 - np.flatnonzero(keep)[-1]))
            sl = slice(lo, len(q) - lo)  # trimmed symmetrically, so P(-Q~) = P[::-1]
            fm = full["mixed"]
            rec["histogram"] = {
                "s": fm["s"],
                "g_c": fm["g_c"],
                "sigma_Q": fm["sigma_Q"],
                "bin_width": width,
                # bin width over the spacing 4/N of the attainable E2 values: below ~1 (only
                # for tiny L) most bins are empty and D measures the lattice of Q values
                "bin_width_over_quantum": width * self.n_sites / 4.0,
                "Q": q[sl],
                "P": density[sl],
                "dP": dp[sl],
            }
        return rec


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def analyze_size(g, L, items, temps, opts: Options, ids=None) -> list[dict]:
    """Records of one (g, L) from ``items = [(chain, A, B, diagnostics)]``, which is emptied.

    ``ids`` name the chains in the records (default: the chain names).
    """
    chains = [c for c, _, _, _ in items]
    n_meas = [len(a) for _, a, _, _ in items]
    se = SizeEnsembles(
        [a for _, a, _, _ in items],
        [b for _, _, b, _ in items],
        [c.beta for c in chains],
        g=g,
        J1=chains[0].J1,
        n_sites=L * L,
        inefficiency=[d["inefficiency"] for _, _, _, d in items],
        opts=opts,
    )
    items.clear()
    t_runs = [c.T for c in chains]
    out = []
    for rec in se.analyze(temps):
        rec = {"g": g, "L": L, "N": L * L, **rec}
        rec.update(chains=[c.name for c in chains] if ids is None else list(ids), T_runs=t_runs)
        rec["n_meas"] = n_meas
        rec["T_outside_runs"] = bool(not min(t_runs) - 1e-12 <= rec["T"] <= max(t_runs) + 1e-12)
        out.append(rec)
    return out


def _flags(rec: dict, block: str) -> list[str]:
    flags = list(rec[block]["flags"])
    if rec.get("T_outside_runs"):
        flags.append("T_outside_runs")
    if rec.get("partial"):
        flags.append("partial")
    return flags


def _clean(obj):
    """JSON-ready copy: arrays to lists, non-finite floats to None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def cmd_fieldmix(args) -> int:
    started = time.time()
    runs = e13.resolve_runs(args.runs, args.out)
    target = e13.analysis_target(runs, args)
    select = e13.group_selection(args)[0]
    opts = Options(
        s_range=(float(args.s_range[0]), float(args.s_range[1])),
        s_grid=args.s_grid,
        bin_frac=args.bin_frac,
        g_search=args.g_search,
        g_window=args.g_window,
        ess_min=args.ess_min,
        blocks=args.blocks,
    )
    if not opts.s_range[0] < opts.s_range[1] or opts.s_grid < 3:
        raise e13.ConfigError("--s-range needs S_MIN < S_MAX and --s-grid >= 3")
    min_meas = args.min_meas if args.min_meas is not None else 10 * args.blocks
    banner(e13.banner_text(NAME, runs, target))
    e13.print_runs(runs, target)
    records, groups = e13.scan_runs(runs, select, target.combined)
    e13.note_short_chains(records, min_meas)
    memory = e13.Memory()
    results = []
    for (g, L), members in groups.items():
        if not any(m.rec["n_meas"] >= max(min_meas, 1) for m in members):
            continue
        memory.reset()
        items, ids = [], []
        for m in members:
            arrays = e13.load_member(m, min_meas)
            if arrays is None:
                continue
            series = e13.chain_series(m.chain, arrays)
            diag = e13.chain_diagnostics(*series, m.chain.every, args.blocks, args.neff_min)
            del series
            items.append((m.chain, arrays["A"], arrays["B"], diag))
            ids.append(m.id)
            m.rec.update(used=True, inefficiency=diag["inefficiency"], n_eff=diag["n_eff"])
            del arrays
        if not items:  # the files changed since they were scanned
            continue
        temps = args.T if args.T else list(dict.fromkeys(c.T for c, _, _, _ in items))
        partial = any(m.rec["status"] != "complete" for m in members if m.rec["used"])
        for rec in analyze_size(g, L, items, temps, opts, ids):
            if target.combined:
                rec["runs"] = e13.group_sources(members)
            rec["chains_not_used"] = [m.id for m in members if m.id not in rec["chains"]]
            rec["partial"] = bool(rec["chains_not_used"]) or partial
            results.append(rec)
            _print(rec)
        memory.report(f"g={g:g} L={L}")
    meta = {
        "experiment": NAME,
        "paper": "Sun & Fan, arXiv:2605.25946, PRB 114, L080406 (generalized field mixing)",
        "definitions": {
            "Q": "E2 - s*E1 with E1 = A/N, E2 = B/N (r = 0; r only rescales Q)",
            "U_Q": "1 - <Q~^4>/(3 <Q~^2>^2), Q~ = Q - <Q>",
            "g_c(s)": "root of <Q~^3> = 0 in g' (reweighting at fixed beta), nearest the simulated g",
            "s*": "argmin_s D(s), D = sum_bins |P(Q~) - P(-Q~)| dQ, symmetric bins of width bin_frac*std(Q~)",
            "choice": "the symmetry measure D and the skewness condition are OUR operational definition",
            "ess_fraction": "Kish ESS at (T, g_c) / Kish ESS at (T, g simulated)",
            "reweighting": "MBAR in beta over all chains of (g, L), then exp(-beta (J2' - J2) B)",
        },
    }
    if target.combined:
        meta.update(name=target.name, runs=e13.describe_runs(runs), out_dir=str(target.out_dir))
    else:
        meta.update(config=runs[0].cfg, run_dir=str(runs[0].run_dir))
    if target.selection is not None:
        meta["selection"] = target.selection
    meta.update(
        created=e13._now(),
        critmc_version=critmc.__version__,
        blocks=opts.blocks,
        s_range=list(opts.s_range),
        s_grid=opts.s_grid,
        bin_frac=opts.bin_frac,
        g_search=opts.g_search,
        g_window=opts.g_window,
        ess_min=opts.ess_min,
        min_meas=min_meas,
        wall_time_s=round(time.time() - started, 1),
    )
    payload = {"meta": meta, "chains": records, "results": results}
    target.out_dir.mkdir(parents=True, exist_ok=True)
    out, summary = target.path("fieldmix", ".json"), target.path("fieldmix", ".md")
    e13.atomic_write_text(out, json.dumps(_clean(payload), indent=1) + "\n")
    e13.atomic_write_text(summary, summary_markdown(target.name, payload))
    print(f"\n  results -> {out}\n  summary -> {summary}")
    if not args.no_plots and results:
        for path in plot(target.figure_stem, results, target.out_dir):
            print(f"  figure  -> {path}")
    return 0


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _fv(block: dict, key: str) -> str:
    return e13._fv(block.get(key), block.get("d" + key))


def _print(rec: dict) -> None:
    m, z = rec["mixed"], rec["s0"]
    head = f"  g={rec['g']:g} L={rec['L']:4d} T={rec['T']:g}:"
    if m["g_c"] is None:
        line = f"{head} no zero of <Q~^3> in the g window"
    else:
        line = (
            f"{head} s*={_fv(m, 's')} g_c={_fv(m, 'g_c')} U_Q={_fv(m, 'U_Q')} "
            f"D={_fv(m, 'D')} ESS frac={m['full']['ess_fraction']:.3g}"
        )
    if z["g_c"] is not None:
        line += f" | s=0: g_c={_fv(z, 'g_c')} U_Q={_fv(z, 'U_Q')} D={_fv(z, 'D')}"
    flags = _flags(rec, "mixed")
    print(line + (f"  [{', '.join(flags)}]" if flags else ""), flush=True)


def summary_markdown(name: str, payload: dict) -> str:
    meta = payload["meta"]
    lines = [
        f"# E13 generalized field mixing: `{name}`",
        "",
        f"Analysed {meta['created']} (critmc {meta['critmc_version']}). Method of Sun & Fan, "
        "arXiv:2605.25946, as far as the paper specifies it: Q = E2 - s E1 (r = 0), "
        "U_Q = 1 - <Q~^4>/(3<Q~^2>^2). Our operational definition of the point: g_c(s) is "
        "the root of <Q~^3> = 0 (reweighting in g at fixed T after MBAR in beta), and s* "
        "minimises D(s) = sum |P(Q~) - P(-Q~)| dQ on symmetric bins of "
        f"{meta['bin_frac']:g} std(Q~). s scanned over [{meta['s_range'][0]:g}, "
        f"{meta['s_range'][1]:g}] ({meta['s_grid']} points). Errors: jackknife over "
        f"{meta['blocks']} blocks per chain (rough for s*, an arg-min). ESS frac = Kish ESS at "
        f"g_c / at the simulated g; flagged below {meta['ess_min']:g} or for "
        f"|g_c - g| > {meta['g_window']:g}.",
        "",
        *e13.selection_lines(meta),
        *e13.runs_lines(meta, payload["results"]),
        "| g | L | T | s* | g_c(L) | g_c - g | U_Q | D(s*) | ESS frac | g_c(s=0) | U_Q(s=0) "
        "| D(0) | flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["results"]:
        m, z = r["mixed"], r["s0"]
        dg = "-" if m["g_c"] is None else f"{m['g_c_minus_g']:+.4g}"
        ess = "-" if m["g_c"] is None else f"{m['full']['ess_fraction']:.3g}"
        flags = _flags(r, "mixed") + [f"s=0: {f}" for f in z["flags"]]
        lines.append(
            f"| {r['g']:g} | {r['L']} | {r['T']:g} | {_fv(m, 's')} | {_fv(m, 'g_c')} | {dg} | "
            f"{_fv(m, 'U_Q')} | {_fv(m, 'D')} | {ess} | {_fv(z, 'g_c')} | {_fv(z, 'U_Q')} | "
            f"{_fv(z, 'D')} | {', '.join(flags)} |"
        )
    lines += [
        "",
        "D lies in [0, 2]; its noise floor grows with the number of bins and falls with the "
        "number of effective samples. P_L(Q~) at (s*, g_c) with jackknife errors is in "
        "fieldmix.json (`results[].histogram`).",
    ]
    return "\n".join(lines) + "\n"


def plot(stem: str, results: list[dict], run_dir: Path) -> list[Path]:
    from critmc import plotting as P

    paths = []
    for g, T in dict.fromkeys((r["g"], r["T"]) for r in results):
        rows = sorted((r for r in results if r["g"] == g and r["T"] == T), key=lambda r: r["L"])
        rows = rows[-8:]
        colors = P.ordinal_colors(len(rows)) if len(rows) <= 5 else P.CATEGORICAL[: len(rows)]
        fig, axes = P.figure(2, 1, width=3.4, height=2.7)
        for r, col in zip(rows, colors):
            cv = r["D_curve"]
            axes[0].plot(cv["s"], cv["D"], color=col, label=f"L = {r['L']}")
            h = r["histogram"]
            if h is not None:
                x = np.asarray(h["Q"]) / h["sigma_Q"]
                p = np.asarray(h["P"]) * h["sigma_Q"]
                axes[1].plot(x, p, color=col, label=f"L = {r['L']}, s* = {h['s']:.3g}")
                axes[1].plot(-x, p, color=col, linestyle=":", linewidth=0.8)
        axes[0].set_xlabel("s")
        axes[0].set_ylabel("D(s) at g_c(s)")
        axes[0].set_title(f"a  histogram asymmetry, g = {g:g}, T = {T:g}")
        axes[0].legend(fontsize=7.5)
        axes[1].set_xlabel("Q~ / std(Q~)")
        axes[1].set_ylabel("std(Q~) P(Q~)")
        axes[1].set_title("b  P(Q~) at (s*, g_c); dotted: mirrored")
        axes[1].legend(fontsize=7)
        paths.append(P.save(fig, run_dir / f"{stem}_fieldmix_g{g:g}_T{T:g}.png"))
    return paths


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="e13_fieldmix.py",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Details: see the module docstring of experiments/e13_fieldmix.py",
    )
    e13.add_run_arguments(p)
    p.add_argument("--out", default=None, help="base output directory (as for e13_j1j2.py)")
    p.add_argument(
        "--T",
        type=float,
        nargs="+",
        default=None,
        help="analysis temperatures (default: the simulated T of each (g, L))",
    )
    p.add_argument("--blocks", type=int, default=32, help="jackknife blocks per chain")
    p.add_argument(
        "--s-range", type=float, nargs=2, default=[-2.0, 2.0], metavar=("S_MIN", "S_MAX")
    )
    p.add_argument("--s-grid", type=int, default=81, help="points of the s scan")
    p.add_argument("--bin-frac", type=float, default=0.1, help="bin width of P(Q~) in std(Q~)")
    p.add_argument("--g-search", type=float, default=0.05, help="search g_c within g +- this")
    p.add_argument("--g-window", type=float, default=0.01, help="flag |g_c - g| above this")
    p.add_argument("--ess-min", type=float, default=0.05, help="flag ESS fractions below this")
    p.add_argument("--min-meas", type=int, default=None, help="shortest usable chain (10 x blocks)")
    p.add_argument("--neff-min", type=float, default=100.0, help="as for e13_j1j2.py analyze")
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    wants_help = "-h" in argv or "--help" in argv
    if not wants_help and all(a.startswith("-") or a.isdigit() for a in argv):
        # run_all.py calls every script with options such as --quick; this one needs a config
        print(
            f"{NAME}: analysis of E13 run directories; use 'RUN [RUN ...]' (see --help). Nothing to do."
        )
        return 0
    args = build_parser().parse_args(argv)
    if args.out is None:
        args.out = str(e13.default_out())
    try:
        return cmd_fieldmix(args)
    except (e13.ConfigError, e13.StaleCacheError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
