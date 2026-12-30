"""Spin models: Hamiltonians on a lattice bound to their compiled kernels.

A model knows how to create states, which update moves it supports, how to
advance a Markov chain through its ``run`` kernel, and how to turn the raw
measurement streams into per-site observables.  Models are cheap, stateless
descriptions; the evolving chain lives in :class:`critmc.sim.Simulation`.

Conventions (``J = k_B = 1`` throughout):

* Ising   ``H = -sum_<ij> s_i s_j - h sum_i s_i``
* Potts   ``H = -sum_<ij> delta(s_i, s_j)``
* O(n)    ``H = -sum_<ij> S_i . S_j``
* J1-J2   ``H = J1 sum_<ij> s_i s_j + J2 sum_<<ij>> s_i s_j`` (note ``+J``: the
  default ``J1 = -1`` is ferromagnetic; ``<<ij>>`` are diagonal neighbours)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .kernels import ising as k_ising
from .kernels import j1j2 as k_j1j2
from .kernels import on as k_on
from .kernels import potts as k_potts
from .kernels.common import N_AUX, Workspace
from .lattice import Lattice, make_lattice, square_nnn

__all__ = [
    "Model",
    "Ising",
    "Potts",
    "ON",
    "XY",
    "Heisenberg",
    "J1J2",
    "build_model",
    "derive",
]


class Model(ABC):
    """Base class of all lattice spin models."""

    kind: str = ""
    updates: tuple[str, ...] = ()
    two_state: bool = False  # the only Metropolis proposal is a flip, s_i -> -s_i

    def __init__(self, lattice: Lattice):
        self.lattice = lattice

    @property
    def n_sites(self) -> int:
        return self.lattice.n_sites

    # -- states --------------------------------------------------------------
    @abstractmethod
    def initial_state(self, start: str, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def energy(self, state: np.ndarray) -> float: ...

    # -- chain evolution -----------------------------------------------------
    @abstractmethod
    def begin(self, state: np.ndarray) -> dict[str, Any]:
        """Running quantities tracked incrementally by the kernels."""

    @abstractmethod
    def advance(
        self,
        state: np.ndarray,
        running: dict[str, Any],
        beta: float,
        rng: np.random.Generator,
        schedule: np.ndarray,
        n_meas: int,
        ws: Workspace,
    ) -> dict[str, np.ndarray]:
        """Run ``n_meas`` schedule applications and return the raw measurements."""

    def check_updates(self, names: list[str]) -> None:
        bad = [n for n in names if n not in self.updates]
        if bad:
            raise ValueError(
                f"{type(self).__name__} does not support updates {bad}; "
                f"available: {list(self.updates)}"
            )

    # -- bookkeeping ----------------------------------------------------------
    def spec(self) -> dict[str, Any]:
        """Plain description of the model; :func:`build_model` turns it back into a model.

        ``shape`` is present only when the extents differ.  It is a list so that a
        spec read back from JSON compares equal.
        """
        spec = {"model": self.kind, "lattice": self.lattice.name, "L": self.lattice.L}
        if len(set(self.lattice.shape)) > 1:
            spec["shape"] = list(self.lattice.shape)
        return spec

    def meta(self) -> dict[str, Any]:
        """Metadata needed to interpret raw measurements without the model object."""
        return {
            **self.spec(),
            "N": self.n_sites,
            "dim": self.lattice.dim,
            "n_bonds": self.lattice.n_bonds,
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.lattice!r})"


def _check_two_state_metropolis(lattice: Lattice, names: list[str]) -> None:
    """Reject typewriter Metropolis alone where it is not ergodic for two-state spins.

    At zero field a flip with ``dE = 0`` is always accepted, so in typewriter
    order zero-energy moves are forced and cascade deterministically.  On a
    ring of ``L >= 3`` sites every domain wall is swept along with the update
    (only ``2 L`` of the ``2^L`` states are reachable from the ordered state);
    on the ``2 x 2`` torus the states with one reversed spin on site 1 or 2
    form closed two-cycles.  The chain then samples the wrong set of states.
    """
    reducible = (lattice.dim == 1 and lattice.n_sites >= 3) or (
        lattice.name == "square" and lattice.shape == (2, 2)
    )
    if reducible and set(names) == {"metropolis"}:
        raise ValueError(
            f"sequential 'metropolis' alone is not ergodic for two-state spins on {lattice!r}; "
            "use 'metropolis-random', 'heatbath' or a cluster update"
        )


class Ising(Model):
    """Ising model with optional uniform field ``h``."""

    kind = "ising"
    two_state = True
    updates = ("metropolis", "metropolis-random", "heatbath", "wolff", "sw", "swendsen-wang")

    def __init__(self, lattice: Lattice, h: float = 0.0):
        super().__init__(lattice)
        self.h = float(h)
        if not math.isfinite(self.h):
            raise ValueError(f"field h must be finite, got {h}")

    def check_updates(self, names: list[str]) -> None:
        super().check_updates(names)
        cluster = {"wolff", "sw", "swendsen-wang"}
        if self.h != 0.0 and cluster.intersection(names):
            raise ValueError("cluster updates require zero field h")
        if self.h == 0.0:
            _check_two_state_metropolis(self.lattice, names)

    def initial_state(self, start, rng):
        n = self.n_sites
        if start == "random":
            return (2 * rng.integers(0, 2, size=n) - 1).astype(np.int8)
        if start in ("ordered", "up"):
            return np.ones(n, dtype=np.int8)
        if start == "down":
            return -np.ones(n, dtype=np.int8)
        raise ValueError(f"unknown start {start!r}")

    def energy(self, state):
        return float(k_ising.bond_energy(state, self.lattice.bonds)) - self.h * float(state.sum())

    def begin(self, state):
        return {
            "e_b": int(k_ising.bond_energy(state, self.lattice.bonds)),
            "m": int(k_ising.magnetization(state)),
        }

    def advance(self, state, running, beta, rng, schedule, n_meas, ws):
        e_b = np.empty(n_meas, dtype=np.int64)
        m = np.empty(n_meas, dtype=np.int64)
        aux = np.zeros((n_meas, N_AUX), dtype=np.int64)
        lat = self.lattice
        running["e_b"], running["m"], ws.tag = k_ising.run(
            state,
            lat.nbr,
            lat.bonds,
            float(beta),
            self.h,
            rng,
            schedule,
            n_meas,
            running["e_b"],
            running["m"],
            e_b,
            m,
            aux,
            ws.queue,
            ws.mark,
            ws.tag,
            ws.parent,
            ws.size,
            ws.flag,
        )
        energy = e_b - self.h * m if self.h != 0.0 else e_b
        return {"E": energy, "Eb": e_b, "M": m, "aux": aux}

    def spec(self):
        return {**super().spec(), "h": self.h}


class Potts(Model):
    """q-state Potts model."""

    kind = "potts"
    updates = ("metropolis", "metropolis-random", "heatbath", "wolff", "sw", "swendsen-wang")

    def __init__(self, lattice: Lattice, q: int):
        super().__init__(lattice)
        if q < 2 or q > 127:
            raise ValueError(f"q must be in [2, 127], got {q}")
        self.q = int(q)
        self.two_state = self.q == 2

    def check_updates(self, names: list[str]) -> None:
        super().check_updates(names)
        if self.two_state:  # the proposal is deterministic, as for the Ising model
            _check_two_state_metropolis(self.lattice, names)

    def initial_state(self, start, rng):
        n = self.n_sites
        if start == "random":
            return rng.integers(0, self.q, size=n).astype(np.int8)
        if start in ("ordered", "up"):
            return np.zeros(n, dtype=np.int8)
        raise ValueError(f"unknown start {start!r}")

    def energy(self, state):
        return float(k_potts.bond_energy(state, self.lattice.bonds))

    def begin(self, state):
        counts = np.zeros(self.q, dtype=np.int64)
        k_potts.state_counts(state, self.q, counts)
        return {"energy": int(k_potts.bond_energy(state, self.lattice.bonds)), "counts": counts}

    def advance(self, state, running, beta, rng, schedule, n_meas, ws):
        e = np.empty(n_meas, dtype=np.int64)
        counts = np.empty((n_meas, self.q), dtype=np.int64)
        aux = np.zeros((n_meas, N_AUX), dtype=np.int64)
        lat = self.lattice
        running["energy"], ws.tag = k_potts.run(
            state,
            lat.nbr,
            lat.bonds,
            self.q,
            float(beta),
            rng,
            schedule,
            n_meas,
            running["energy"],
            running["counts"],
            e,
            counts,
            aux,
            ws.queue,
            ws.mark,
            ws.tag,
            ws.parent,
            ws.size,
            ws.flag,
        )
        return {"E": e, "counts": counts, "aux": aux}

    def spec(self):
        return {**super().spec(), "q": self.q}


class ON(Model):
    """Classical O(n) vector model with unit spins."""

    kind = "on"
    updates = (
        "metropolis",
        "metropolis-random",
        "heatbath",
        "overrelax",
        "wolff",
        "sw",
        "swendsen-wang",
    )

    def __init__(self, lattice: Lattice, n: int):
        super().__init__(lattice)
        if n < 2:
            raise ValueError(f"n must be at least 2, got {n} (n = 1 is the Ising model)")
        if n > 3:
            # the heat-bath kernel is specialised to n = 2, 3; everything else is generic
            self.updates = tuple(u for u in self.updates if u != "heatbath")
        self.n = int(n)

    def initial_state(self, start, rng):
        if start == "random":
            s = rng.standard_normal((self.n_sites, self.n))
            s /= np.linalg.norm(s, axis=1, keepdims=True)
            return s
        if start in ("ordered", "up"):
            s = np.zeros((self.n_sites, self.n))
            s[:, 0] = 1.0
            return s
        raise ValueError(f"unknown start {start!r}")

    def energy(self, state):
        return float(k_on.energy(state, self.lattice.bonds))

    def begin(self, state):
        return {"step": 1.0}

    def advance(self, state, running, beta, rng, schedule, n_meas, ws):
        lat = self.lattice
        n_axes = int(lat.bond_axis.max()) + 1
        e = np.empty(n_meas)
        m = np.empty((n_meas, self.n))
        sc = np.empty((n_meas, n_axes))
        ss = np.empty((n_meas, n_axes))
        aux = np.zeros((n_meas, N_AUX), dtype=np.int64)
        ws.tag = k_on.run(
            state,
            lat.nbr,
            lat.bonds,
            lat.bond_axis,
            float(beta),
            float(running["step"]),
            rng,
            schedule,
            n_meas,
            e,
            m,
            sc,
            ss,
            aux,
            ws.queue,
            ws.mark,
            ws.tag,
            ws.parent,
            ws.size,
            ws.flag,
            ws.proj,
        )
        return {"E": e, "M": m, "stiff_c": sc, "stiff_s": ss, "aux": aux}

    def spec(self):
        return {**super().spec(), "n": self.n}


def XY(lattice: Lattice) -> ON:
    """Plane-rotator (XY) model, O(2)."""
    return ON(lattice, 2)


def Heisenberg(lattice: Lattice) -> ON:
    """Classical Heisenberg model, O(3)."""
    return ON(lattice, 3)


class J1J2(Model):
    """Frustrated J1-J2 Ising model on an ``L x L`` square torus.

    ``H = J1 A + J2 B`` with ``A = sum_<ij> s_i s_j`` over nearest and
    ``B = sum_<<ij>> s_i s_j`` over diagonal next-nearest neighbours, as in
    Jin, Sen & Sandvik, PRL 108, 045702 (2012) and Li & Jiang, PTEP 2024,
    053A06, eq. (1).  ``J1 = -1`` (ferromagnetic, the default) and
    ``J2 = g |J1|``; ``g = 0`` is exactly ``Ising(square(L))``.  For ``g > 1/2``
    the ground state is the columnar stripe state, ordered in the stripe
    magnetisations ``Mx = sum_i (-1)^x_i s_i`` and ``My = sum_i (-1)^y_i s_i``.

    Every measurement records ``A`` and ``B`` separately, so a run can be
    reweighted in ``beta`` and in ``g`` (``E = J1 A + g |J1| B``).
    """

    kind = "j1j2"
    two_state = True
    updates = ("metropolis", "metropolis-random", "heatbath")

    def __init__(self, L: int, g: float, J1: float = -1.0):
        lattice, self.nbr2, self.bonds2 = square_nnn(L)
        super().__init__(lattice)
        self.g = float(g)
        self.J1 = float(J1)
        if not (math.isfinite(self.g) and math.isfinite(self.J1)) or self.J1 == 0.0:
            raise ValueError(f"need finite g and a finite, nonzero J1, got g={g}, J1={J1}")
        self.J2 = self.g * abs(self.J1)
        sign = lambda c: (1 - 2 * (c % 2)).astype(np.int64)  # noqa: E731
        self.px = sign(lattice.coords[:, 0])
        self.py = sign(lattice.coords[:, 1])

    def check_updates(self, names: list[str]) -> None:
        """Typewriter Metropolis alone is rejected at ``g = 0``, where it is reducible.

        At ``g = 0`` (the plain Ising model) the staircase states
        ``s = +1 iff x - y > 0`` (coordinates counted from the first site of
        the sweep) and their relatives see ``dE <= 0`` at every visit, so each
        sweep flips every spin and the chain cycles ``s <-> -s`` for ever (32
        closed two-cycles on 4 x 4; such cycles exist for every even L checked,
        4 to 32).  For ``g != 0`` an exact reachability analysis of all 2^16
        states shows typewriter Metropolis is irreducible on 4 x 4 for every sign
        pattern of ``dE`` (including the rational ``g = 1/2, 1, 2`` with nonzero
        ``dE = 0`` moves).  Random-order Metropolis and heat bath are irreducible
        and are the recommended updates.
        """
        super().check_updates(names)
        if self.g == 0.0 and set(names) == {"metropolis"}:
            raise ValueError(
                "sequential 'metropolis' alone is not ergodic for the J1-J2 model at g = 0; "
                "use 'metropolis-random' or 'heatbath'"
            )

    def initial_state(self, start, rng):
        n = self.n_sites
        if start == "random":
            return (2 * rng.integers(0, 2, size=n) - 1).astype(np.int8)
        if start in ("ordered", "up"):
            return np.ones(n, dtype=np.int8)
        if start == "down":
            return -np.ones(n, dtype=np.int8)
        if start == "stripe":  # columnar ground state for g > 1/2, s = (-1)^x
            return self.px.astype(np.int8)
        raise ValueError(f"unknown start {start!r}")

    def bond_sums(self, state: np.ndarray) -> tuple[int, int]:
        """``(A, B)``: nearest- and next-nearest-neighbour bond sums of ``state``."""
        lat = self.lattice
        return int(k_j1j2.bond_sum(state, lat.bonds)), int(k_j1j2.bond_sum(state, self.bonds2))

    def energy(self, state):
        a, b = self.bond_sums(state)
        return self.J1 * a + self.J2 * b

    def begin(self, state):
        a, b = self.bond_sums(state)
        m, mx, my = k_j1j2.magnetizations(state, self.px, self.py)
        return {"A": a, "B": b, "M": int(m), "Mx": int(mx), "My": int(my)}

    def advance(self, state, running, beta, rng, schedule, n_meas, ws):
        out = {k: np.empty(n_meas, dtype=np.int64) for k in ("A", "B", "M", "Mx", "My")}
        aux = np.zeros((n_meas, N_AUX), dtype=np.int64)
        new = k_j1j2.run(
            state,
            self.lattice.nbr,
            self.nbr2,
            self.px,
            self.py,
            float(beta),
            self.J1,
            self.J2,
            rng,
            schedule,
            n_meas,
            running["A"],
            running["B"],
            running["M"],
            running["Mx"],
            running["My"],
            out["A"],
            out["B"],
            out["M"],
            out["Mx"],
            out["My"],
            aux,
        )
        for key, value in zip(("A", "B", "M", "Mx", "My"), new):
            running[key] = int(value)
        energy = self.J1 * out["A"] + self.J2 * out["B"]
        return {"E": energy, **out, "aux": aux}

    def spec(self):
        return {**super().spec(), "g": self.g, "J1": self.J1}

    def meta(self):
        return {**super().meta(), "J2": self.J2, "n_bonds2": int(self.bonds2.shape[0])}

    def __repr__(self) -> str:
        return f"J1J2(L={self.lattice.L}, g={self.g}, J1={self.J1})"


def build_model(spec: dict[str, Any]) -> Model:
    """Inverse of :meth:`Model.spec`."""
    kind = spec["model"]
    if kind == "j1j2":  # builds its own square torus with diagonal neighbours
        if spec.get("lattice", "square") != "square":
            raise ValueError(f"the J1-J2 model needs the square lattice, not {spec['lattice']!r}")
        L, shape = int(spec["L"]), spec.get("shape")
        if shape is not None and list(shape) != [L, L]:
            raise ValueError(f"the J1-J2 model needs an L x L torus, L = {L}, not shape {shape}")
        return J1J2(L, float(spec["g"]), J1=float(spec.get("J1", -1.0)))
    lattice = make_lattice(spec["lattice"], int(spec["L"]), spec.get("shape"))
    if kind == "ising":
        return Ising(lattice, h=float(spec.get("h", 0.0)))
    if kind == "potts":
        return Potts(lattice, int(spec["q"]))
    if kind == "on":
        return ON(lattice, int(spec["n"]))
    raise ValueError(f"unknown model kind {kind!r}")


def derive(raw: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per-site observables from raw measurement streams.

    Returns ``e`` (energy per site), ``absm``, ``m2``, ``m4`` (powers of the order
    parameter per site) and, for the Ising model, the signed ``m``.  For the
    J1-J2 model the order parameter is the stripe magnetisation,
    ``m2 = (Mx^2 + My^2) / N^2``, with components ``mx``, ``my``; ``m`` is the
    uniform magnetisation and ``a``, ``b`` are the bond sums ``A``, ``B`` per site.
    """
    n = float(meta["N"])
    kind = meta["model"]
    out: dict[str, np.ndarray] = {"e": np.asarray(raw["E"], dtype=np.float64) / n}
    if kind == "ising":
        m = raw["M"] / n
        out["m"] = m
        out["m2"] = m * m
    elif kind == "potts":
        q = int(meta["q"])
        rho = raw["counts"] / n
        # simplex order parameter: |m|^2 = (q sum_k rho_k^2 - 1) / (q - 1)
        out["m2"] = np.clip((q * np.sum(rho * rho, axis=1) - 1.0) / (q - 1.0), 0.0, None)
        out["mmax"] = (q * rho.max(axis=1) - 1.0) / (q - 1.0)
    elif kind == "on":
        mv = raw["M"] / n
        out["m2"] = np.sum(mv * mv, axis=1)
    elif kind == "j1j2":
        out["a"] = raw["A"] / n
        out["b"] = raw["B"] / n
        out["m"] = raw["M"] / n
        out["mx"] = raw["Mx"] / n
        out["my"] = raw["My"] / n
        out["m2"] = out["mx"] ** 2 + out["my"] ** 2
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    out["absm"] = np.sqrt(out["m2"])
    out["m4"] = out["m2"] ** 2
    return out
