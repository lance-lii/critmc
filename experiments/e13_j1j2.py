"""E13 - First-order diagnostics of the frustrated J1-J2 Ising model.

A config-driven campaign tool.  Every ``(g, L, T)`` of a JSON config is one long,
independent canonical chain, run in checkpointed chunks so that it can be killed
and resumed at any time; ``analyze`` combines the chains of each ``(g, L)`` by
multi-histogram reweighting (MBAR) in ``beta``::

    python experiments/e13_j1j2.py run CONFIG.json [--out DIR] [--workers N] [--backend cuda]
    python experiments/e13_j1j2.py analyze CONFIG.json [--out DIR] [--no-plots]
    python experiments/e13_j1j2.py analyze RUN [RUN ...] [--name NAME] [--only g=0.56,L=128]

Config (plain JSON; see experiments/e13_configs/README.md)::

    {"name": "g062_week1", "seed": 20261129, "updates": "heatbath",
     "tasks": [{"g": 0.62, "L": 64, "T": [1.035, 1.04, 1.045],
                "therm": 20000, "sweeps": 2000000, "every": 4}]}

``therm``, ``sweeps`` and ``every`` count *sweeps*, i.e. applications of the
``updates`` schedule.  One measurement is recorded every ``every`` sweeps: the
schedule per measurement is ``"4*heatbath"`` (a compound schedule is repeated
``every`` times), which is the same Markov chain as measuring after every sweep
and thinning.  ``therm`` and ``sweeps`` must be multiples of ``every``.

Data go to ``<out>/<name>/`` (``--out`` defaults to ``$CRITMC_DATA``, else
``/workspace/own/j1j2/data``)::

    config.json            the config the data belong to
    status.json            progress of the current/last ``run``
    chains/<chain>.npz     A, B, Mx, My per measurement (int16, int32 for L > 90),
                           spins, RNG state and counters
    analysis.json, summary.md, e13_<name>_g<g>.png      written by ``analyze``

Reproducibility.  Chain ``(g, L, T)`` draws from ``make_rng(seed, g_index, L,
T_index)``: ``g_index`` numbers the distinct g of ``tasks`` in order of first
appearance, ``T_index`` is the position of T in its task's list, so append new g
and T values rather than inserting them.  After every chunk (``--chunk-minutes``)
the chain file is rewritten atomically with the measurements so far and the full
chain state, so a killed run resumes from its last chunk and the data are
bit-identical to those of an uninterrupted run.  A chain file written for other
chain parameters (seed, stream keys, g, L, T, J1, updates, every, therm, start)
raises ``StaleCacheError``; only ``sweeps`` may change, so chains can be extended.

Backends.  ``run --backend cuda`` advances all chains of one lattice size together on a
GPU (experiments/e13_gpu.py, :mod:`critmc.kernels.j1j2_cuda`: four-colour checkerboard
heat bath, Philox4x32-10 random numbers) and writes the same chain files, so ``analyze``
and experiments/e13_fieldmix.py read them unchanged.  The two backends run different
Markov chains, so a chain file records its backend and is refused by the other one.

Analysis, for each ``(g, L)``, with errors from a delete-one-block jackknife that
repeats the whole reweighting (``fss.SizeData``, ``--blocks`` blocks per chain):

* Binder ratio of the stripe order parameter ``U = 2 (1 - <m^4> / (2 <m^2>^2))``
  (Li & Jiang, n = 2) on a T grid, and its crossings ``T*(L, 2L)``;
* specific heat ``C/N = beta^2 N (<e^2> - <e>^2)``: height and position of the peak;
* energy cumulant ``V_L = 1 - <E^4> / (3 <E^2>^2)``: ``V_min``, its position, ``2/3 - V_min``;
* the energy histogram ``P(e)``.  All energies lie on ``E = J1 A + J2 B`` with A, B
  in steps of 4, so the histogram uses bins of ``--bin-quanta`` energy quanta
  ``4 |J1|`` (width ``4 k |J1| / N`` in e; every bin holds the same number of
  attainable levels; edges are offset from the quantum grid).  If ``P(e)`` at the
  specific-heat peak is bimodal (after light smoothing, a valley at least
  ``MIN_BARRIER`` below the lower peak), it is evaluated at the temperature of
  equal peak heights: peak positions ``e_- < e_+`` (``Delta e = e_+ - e_-``),
  barrier ``Delta F = ln(P_max / P_min)`` and ``Delta F / L``, from the unsmoothed
  histogram with parabolic interpolation of ``ln P`` around each extremum;
* per chain, ``tau_int`` of E and m^2 (``stats.gamma_method``) and the effective
  number of samples ``N / (2 tau_int)``; chains below ``--neff-min`` are flagged.
  MBAR weights each chain by its statistical inefficiency ``2 tau_int(E)``.

Unfinished chains are analysed with what is checkpointed and marked ``partial``.

Several runs.  ``analyze RUN [RUN ...]`` (configs or run directories) combines the chains
of several runs, e.g. two campaigns with different seeds and temperature sets.  Every chain
is checked against the config of its own run; all chains with the same ``(g, L)`` then form
one reweighting group, each chain a state of its own (two chains at the same T from
different runs are independent and both used).  The results go to ``<out>/<NAME>/``
(``--name``, default the run names joined by ``+``); chains are named ``<run>/<chain>``, and
``summary.md`` lists the runs and chains of every group.  With one run and no ``--name``
everything is written to the run directory as before.

Subsets and memory.  ``--only g=0.56,L=128`` (repeatable; ``g=`` or ``L=`` alone also work),
``--g`` and ``--L`` restrict the analysis to some ``(g, L)`` groups; the output files then
carry the selection in their names (``analysis_g0.56_L128.json``, ...), so groups can be
analysed one at a time.  The chains of one ``(g, L)`` are loaded only when that group is
analysed and freed afterwards (the previous size stays alive only while its crossing with
``2 L`` is still to be computed), and the log reports the peak resident memory of each group.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import queue
import re
import signal
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from common import banner
from scipy.optimize import brentq

import critmc
from critmc import J1J2, Simulation
from critmc.fss import SizeData, _jackknife, binder_crossing, format_value, peak
from critmc.io import load_npz, save_npz, to_jsonable
from critmc.reweight import MultiHistogram, binder_ratio, energy_cumulant, observables_from_weights
from critmc.rng import make_rng
from critmc.runner import StaleCacheError, default_workers
from critmc.sim import parse_updates
from critmc.stats import gamma_method

try:
    import resource
except ImportError:  # Windows
    resource = None

NAME = "e13_j1j2"
DEFAULT_OUT = "/workspace/own/j1j2/data"
FORMAT = 1  # version of the chain-file layout
MEAS_KEYS = ("A", "B", "Mx", "My")
SUB_STEPS = 1 << 18  # measurements per Simulation call (bounds the int64 temporaries)
FIRST_CHUNK_S = 20.0  # the first chunk of a session calibrates the speed
GUESS_RATE = 2e7  # site updates per second assumed before the first chunk
MIN_BARRIER = 0.05  # ln(P_peak / P_valley) of the smoothed P(e) that counts as bimodal
EDGE_SHIFT = 1e-6  # bin edges sit this fraction of a bin off the half-quantum grid


class ConfigError(ValueError):
    """The config is invalid."""


class LockedError(RuntimeError):
    """Another ``run`` holds the run directory."""


BACKENDS = ("cpu", "cuda")
TOP_KEYS = {"name", "seed", "updates", "start", "J1", "therm", "sweeps", "every", "tasks"}
TASK_KEYS = {"g", "L", "T", "therm", "sweeps", "every", "updates", "start"}


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _ignored(key: str) -> bool:
    return key.startswith("_") or key == "comment"


def _int(value, what: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ConfigError(f"{what} must be an integer, got {value!r}")
    if int(value) < minimum:
        raise ConfigError(f"{what} must be >= {minimum}, got {value}")
    return int(value)


def normalize_config(cfg: dict) -> dict:
    """Validate a config and fill in the defaults; raises :class:`ConfigError`."""
    try:
        return _normalize(cfg)
    except ConfigError:
        raise
    except (ValueError, TypeError, KeyError) as exc:  # e.g. from J1J2 or parse_updates
        raise ConfigError(str(exc)) from None


def _normalize(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ConfigError("the config must be a JSON object")
    unknown = sorted(k for k in cfg if k not in TOP_KEYS and not _ignored(k))
    if unknown:
        raise ConfigError(f"unknown config keys {unknown}; allowed: {sorted(TOP_KEYS)}")
    name = cfg.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ConfigError(
            f"config 'name' must be a plain file name (letters, digits, ._-), got {name!r}"
        )
    out = {
        "name": name,
        "seed": _int(cfg.get("seed"), "seed", 0),
        "J1": float(cfg.get("J1", -1.0)),
        "updates": str(cfg.get("updates", "heatbath")),
        "start": str(cfg.get("start", "random")),
    }
    tasks = cfg.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ConfigError("config 'tasks' must be a non-empty list")
    out["tasks"] = []
    for i, task in enumerate(tasks):
        where = f"tasks[{i}]"
        if not isinstance(task, dict):
            raise ConfigError(f"{where} must be an object")
        bad = sorted(k for k in task if k not in TASK_KEYS and not _ignored(k))
        if bad:
            raise ConfigError(f"{where}: unknown keys {bad}; allowed: {sorted(TASK_KEYS)}")
        if "g" not in task or "L" not in task or "T" not in task:
            raise ConfigError(f"{where} needs 'g', 'L' and 'T'")
        temps = task["T"] if isinstance(task["T"], list) else [task["T"]]
        temps = [float(t) for t in temps]
        if not temps or not all(np.isfinite(t) and t > 0 for t in temps):
            raise ConfigError(f"{where}: T must be a non-empty list of positive temperatures")
        if len(set(temps)) != len(temps):
            raise ConfigError(f"{where}: repeated temperatures in {temps}")
        row = {"g": float(task["g"]), "L": _int(task["L"], f"{where}.L", 4), "T": temps}
        for key in ("therm", "sweeps", "every"):
            if key not in task and key not in cfg:
                raise ConfigError(
                    f"{where}: '{key}' is missing (give it per task or at the top level)"
                )
            value = task.get(key, cfg.get(key))
            row[key] = _int(value, f"{where}.{key}", 1 if key != "therm" else 0)
        for key in ("therm", "sweeps"):
            if row[key] % row["every"]:
                raise ConfigError(
                    f"{where}: {key} = {row[key]} is not a multiple of every = {row['every']}"
                )
        row["updates"] = str(task.get("updates", out["updates"]))
        row["start"] = str(task.get("start", out["start"]))
        out["tasks"].append(row)
    chains_of(out)  # model-level checks: L, g, J1, updates, start, duplicates
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from None
    except OSError as exc:
        raise ConfigError(f"cannot read the config: {exc}") from None
    return normalize_config(cfg)


def measurement_schedule(updates: str, every: int) -> str:
    """Schedule applied per measurement: ``every`` applications of ``updates``."""
    rows = parse_updates(updates)
    if len(rows) == 1:
        name, k = rows[0]
        return f"{(k or 1) * every}*{name}"
    one = "+".join(name if k is None else f"{k}*{name}" for name, k in rows)
    return "+".join([one] * every)


@dataclass(frozen=True)
class Chain:
    """One canonical chain of the campaign."""

    name: str
    g: float
    L: int
    T: float
    g_index: int
    T_index: int
    therm: int
    sweeps: int
    every: int
    updates: str
    start: str
    J1: float
    seed: int
    backend: str = "cpu"

    @property
    def beta(self) -> float:
        return 1.0 / self.T

    @property
    def keys(self) -> tuple[int, int, int]:
        return (self.g_index, self.L, self.T_index)

    @property
    def n_sites(self) -> int:
        return self.L * self.L

    @property
    def schedule(self) -> str:
        return measurement_schedule(self.updates, self.every)

    @property
    def therm_steps(self) -> int:
        return self.therm // self.every

    @property
    def target_meas(self) -> int:
        return self.sweeps // self.every

    @property
    def cost_per_sweep(self) -> float:
        """Single-site updates per sweep, the unit of work for scheduling and ETAs."""
        return float(self.n_sites * sum(k or 1 for _, k in parse_updates(self.updates)))

    def identity(self) -> dict:
        """Everything that determines the trajectory; the target length is not part of it.

        Chains of the cpu backend have no ``backend`` entry (the files written before
        there was a choice); cuda chains also record their generator and update order.
        """
        ident = {
            "model": "j1j2",
            "g": self.g,
            "L": self.L,
            "T": self.T,
            "J1": self.J1,
            "updates": self.updates,
            "every": self.every,
            "schedule": self.schedule,
            "therm": self.therm,
            "start": self.start,
            "seed": self.seed,
            "keys": self.keys,
        }
        if self.backend != "cpu":
            from critmc.kernels import j1j2_cuda

            ident.update(
                backend=self.backend, rng=j1j2_cuda.RNG_NAME, algorithm=j1j2_cuda.ALGORITHM
            )
        return to_jsonable(ident)


def chains_of(cfg: dict) -> list[Chain]:
    g_order: list[float] = []
    seen: set[tuple[float, int]] = set()
    chains = []
    for task in cfg["tasks"]:
        g, L = task["g"], task["L"]
        if (g, L) in seen:
            raise ConfigError(f"(g, L) = ({g}, {L}) appears in two tasks; merge their T lists")
        seen.add((g, L))
        if g not in g_order:
            g_order.append(g)
        model = J1J2(L, g, J1=cfg["J1"])  # checks L, g and J1
        model.check_updates([name for name, _ in parse_updates(task["updates"])])
        model.initial_state(task["start"], np.random.default_rng(0))  # checks the start
        for ti, T in enumerate(task["T"]):
            chains.append(
                Chain(
                    name=f"g{g:.10g}_L{L}_T{T:.10g}",
                    g=g,
                    L=L,
                    T=T,
                    g_index=g_order.index(g),
                    T_index=ti,
                    therm=task["therm"],
                    sweeps=task["sweeps"],
                    every=task["every"],
                    updates=task["updates"],
                    start=task["start"],
                    J1=cfg["J1"],
                    seed=cfg["seed"],
                )
            )
    names = [c.name for c in chains]
    if len(set(names)) != len(names):
        raise ConfigError("two chains share a file name; temperatures must differ in 10 digits")
    return chains


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def default_out() -> Path:
    return Path(os.environ.get("CRITMC_DATA") or DEFAULT_OUT)


def _replace(src: Path, dst: Path) -> None:
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: the target is open in a reader (e.g. analyze)
            if attempt == 19:
                raise
            time.sleep(0.25)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # not possible on Windows
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    _replace(tmp, path)


def atomic_save_npz(path: Path, arrays: dict, meta: dict) -> None:
    tmp = path.with_name(path.name[: -len(".npz")] + ".part.npz")
    save_npz(tmp, arrays, meta)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    _replace(tmp, path)
    _fsync_dir(path.parent)


def read_meta(path: Path) -> dict:
    """Metadata of a chain file without loading its arrays (the entry io.save_npz writes)."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["__meta__"]))


def check_identity(chain: Chain, meta: dict, path: Path, strict: bool = False) -> None:
    """Raise :class:`StaleCacheError` unless ``path`` holds the data of ``chain``.

    ``strict`` (running, resuming) also requires the backend of ``chain``; otherwise
    (analysis) the file may come from either backend.
    """
    found = meta.get("chain")
    if isinstance(found, dict):
        file_backend = found.get("backend", "cpu")
        if file_backend != chain.backend and file_backend in BACKENDS:
            if strict:
                raise StaleCacheError(
                    f"{path} was written by the {file_backend} backend and cannot be continued "
                    f"with --backend {chain.backend}: the backends run different Markov chains "
                    "with different random number generators, so their checkpoints are never "
                    f"mixed. Continue with --backend {file_backend}, or use another config name "
                    "or --out directory."
                )
            chain = replace(chain, backend=file_backend)
    wanted = chain.identity()
    if found == wanted:
        return
    if not isinstance(found, dict):
        detail = "it does not record its chain parameters"
    else:
        detail = "; ".join(
            f"{k}: file has {found.get(k)!r}, config wants {wanted.get(k)!r}"
            for k in [*wanted, *(k for k in found if k not in wanted)]
            if found.get(k) != wanted.get(k)
        )
    raise StaleCacheError(
        f"{path} belongs to a different chain ({detail}). Its data cannot be mixed with this "
        "config: use a new config name, or delete the file to restart the chain. (The stream keys "
        "follow the order of g values and of each T list: append new values, do not insert.)"
    )


def measurement_dtype(L: int):
    """Smallest integer type for A, B (|.| <= 2N) and Mx, My (|.| <= N)."""
    return np.int16 if 2 * L * L <= np.iinfo(np.int16).max else np.int32


def chain_path(run_dir: Path, chain: Chain) -> Path:
    return run_dir / "chains" / f"{chain.name}.npz"


# ---------------------------------------------------------------------------
# one chain, advanced chunk by chunk
# ---------------------------------------------------------------------------
class ChainState:
    """A chain being advanced: the Simulation and the measurements recorded so far."""

    def __init__(self, chain: Chain, path: Path):
        self.chain = chain
        self.path = path
        self.dtype = measurement_dtype(chain.L)
        model = J1J2(chain.L, chain.g, J1=chain.J1)
        if path.exists():
            arrays, meta = load_npz(path)
            check_identity(chain, meta, path, strict=True)
            bits = np.random.PCG64DXSM()
            bits.state = meta["rng"]
            self.sim = Simulation(
                model,
                chain.beta,
                chain.schedule,
                seed=np.random.Generator(bits),
                state=arrays["spins"],
            )
            if self.sim.running != meta["running"]:
                raise RuntimeError(f"{path}: the stored spins do not reproduce the stored sums")
            self.meas = {k: arrays[k] for k in MEAS_KEYS}
            self.progress = dict(meta["progress"])
            self.created = meta["created"]
            if any(len(v) != self.progress["meas"] for v in self.meas.values()):
                raise RuntimeError(f"{path}: measurement count does not match its record")
        else:
            rng = make_rng(chain.seed, *chain.keys)
            self.sim = Simulation(model, chain.beta, chain.schedule, seed=rng, start=chain.start)
            self.meas = {k: np.empty(0, dtype=self.dtype) for k in MEAS_KEYS}
            self.progress = {"therm_steps": 0, "meas": 0, "chunks": 0, "wall_s": 0.0}
            self.created = _now()

    @property
    def therm_left(self) -> int:
        return max(0, self.chain.therm_steps - self.progress["therm_steps"])

    @property
    def meas_left(self) -> int:
        return max(0, self.chain.target_meas - self.progress["meas"])

    @property
    def complete(self) -> bool:
        return self.therm_left == 0 and self.meas_left == 0

    def step(self, n: int) -> int:
        """Advance by up to ``n`` measurement steps (thermalisation first); returns the number done."""
        if self.therm_left:
            n = min(n, self.therm_left)
            for k in _pieces(n):
                self.sim.thermalize(k, tune=False)
            self.progress["therm_steps"] += n
            return n
        n = min(n, self.meas_left)
        parts = {key: [self.meas[key]] for key in MEAS_KEYS}
        for k in _pieces(n):
            ts = self.sim.run(k)
            for key in MEAS_KEYS:  # values fit by construction, see measurement_dtype
                parts[key].append(ts.raw[key].astype(self.dtype))
        self.meas = {key: np.concatenate(v) for key, v in parts.items()}
        self.progress["meas"] += n
        return n

    def save(self) -> None:
        meta = {
            "format": FORMAT,
            "chain": self.chain.identity(),
            "name": self.chain.name,
            "target": {"therm": self.chain.therm, "sweeps": self.chain.sweeps},
            "progress": self.progress,
            "complete": self.complete,
            "rng": self.sim.rng.bit_generator.state,
            "running": self.sim.running,
            "created": self.created,
            "updated": _now(),
            "critmc_version": critmc.__version__,
        }
        atomic_save_npz(self.path, {"spins": self.sim.state, **self.meas}, meta)

    def message(self, event: str, **extra) -> dict:
        c = self.chain
        return {
            "event": event,
            "chain": c.name,
            "therm_sweeps": self.progress["therm_steps"] * c.every,
            "sweeps": self.progress["meas"] * c.every,
            "meas": self.progress["meas"],
            "time": time.time(),
            **extra,
        }


def _pieces(n: int):
    while n > 0:
        k = min(n, SUB_STEPS)
        yield k
        n -= k


def advance_chain(
    chain: Chain,
    path: Path,
    *,
    emit,
    chunk_seconds: float = 180.0,
    chunk_sweeps: int | None = None,
    max_chunks: int | None = None,
    parent: int | None = None,
) -> dict:
    """Run one chain to its target length, saving a checkpoint after every chunk."""
    st = ChainState(chain, path)
    emit(st.message("start"))
    step_cost = chain.cost_per_sweep * chain.every
    rate = None  # measurement steps per second
    n_chunks = 0
    while not st.complete:
        if chunk_sweeps is not None:
            n = max(1, chunk_sweeps // chain.every)
        else:
            target = chunk_seconds if rate else min(chunk_seconds, FIRST_CHUNK_S)
            n = max(1, int(target * (rate or GUESS_RATE / step_cost)))
        t0 = time.perf_counter()
        done = st.step(n)
        dt = time.perf_counter() - t0
        if dt > 0:
            rate = done / dt
        st.progress["chunks"] += 1
        st.progress["wall_s"] += dt
        st.save()
        n_chunks += 1
        speed = rate * chain.every if rate else None
        if st.complete:
            emit(st.message("done", rate=speed, chunk_s=dt))
            return dict(st.progress)
        emit(st.message("chunk", rate=speed, chunk_s=dt))
        if max_chunks is not None and n_chunks >= max_chunks:
            emit(st.message("stopped"))
            return dict(st.progress)
        if parent is not None and os.getppid() != parent:  # orphaned: the run was killed
            return dict(st.progress)
    emit(st.message("done"))
    return dict(st.progress)


# ---------------------------------------------------------------------------
# run: scheduling, progress and status
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_duration(seconds) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h}h{m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d{h:02d}h"


class Monitor:
    """Progress lines (stdout) and ``status.json`` of a ``run``, kept by the main process."""

    def __init__(self, run_dir: Path, cfg: dict, chains: list[Chain], progress: dict, workers: int):
        self.path = run_dir / "status.json"
        self.name = cfg["name"]
        self.workers = workers
        self.started = time.time()
        self.session_work = 0.0
        self.extra: dict = {}  # further entries of status.json
        self.rows: dict[str, dict] = {}
        for c in chains:
            pr = progress.get(c.name, {})
            therm = min(c.therm, pr.get("therm_steps", 0) * c.every)
            sweeps = min(c.sweeps, pr.get("meas", 0) * c.every)
            done = therm >= c.therm and sweeps >= c.sweeps
            self.rows[c.name] = {
                "g": c.g,
                "L": c.L,
                "T": c.T,
                "state": "done" if done else "pending",
                "therm_sweeps": therm,
                "therm_target": c.therm,
                "sweeps": sweeps,
                "sweeps_target": c.sweeps,
                "rate_sweeps_per_s": None,
                "eta_s": None,
                "updated": None,
                "cost": c.cost_per_sweep,
            }

    def _remaining(self, r: dict) -> float:
        return (r["therm_target"] - r["therm_sweeps"]) + (r["sweeps_target"] - r["sweeps"])

    def overall(self) -> tuple[float, float | None]:
        total = sum(
            (r["therm_target"] + r["sweeps_target"]) * r["cost"] for r in self.rows.values()
        )
        done = sum((r["therm_sweeps"] + r["sweeps"]) * r["cost"] for r in self.rows.values())
        left = sum(
            self._remaining(r) * r["cost"] for r in self.rows.values() if r["state"] != "failed"
        )
        elapsed = time.time() - self.started
        eta = (
            left / (self.session_work / elapsed) if self.session_work > 0 and elapsed > 0 else None
        )
        running = [r["eta_s"] for r in self.rows.values() if r["state"] in ("running", "therm")]
        running = [x for x in running if x is not None]
        if eta is not None and running:
            eta = max(eta, max(running))  # the slowest running chain bounds the end
        return (done / total if total else 1.0), (0.0 if left == 0 else eta)

    def handle(self, msg: dict) -> None:
        r = self.rows[msg["chain"]]
        event = msg["event"]
        r["updated"] = _now()
        if event == "error":
            r["state"] = "failed"
            r["error"] = msg["error"].strip().splitlines()[-1]
            print(f"{_now()}  {msg['chain']}: FAILED\n{msg['error']}", flush=True)
            self.write()
            return
        before = r["therm_sweeps"] + r["sweeps"]
        r["therm_sweeps"] = min(r["therm_target"], msg["therm_sweeps"])
        r["sweeps"] = min(r["sweeps_target"], msg["sweeps"])
        self.session_work += (r["therm_sweeps"] + r["sweeps"] - before) * r["cost"]
        if msg.get("rate"):
            r["rate_sweeps_per_s"] = msg["rate"]
        rate = r["rate_sweeps_per_s"]
        r["eta_s"] = self._remaining(r) / rate if rate else None
        if event == "done":
            r["state"], r["eta_s"] = "done", 0.0
        elif event == "stopped":
            r["state"] = "stopped"
        else:
            r["state"] = "therm" if r["therm_sweeps"] < r["therm_target"] else "running"
        print(self.line(msg["chain"], event), flush=True)
        self.write()

    def line(self, name: str, event: str) -> str:
        r = self.rows[name]
        head = f"{_now()}  g={r['g']:g} L={r['L']} T={r['T']:g}"
        if r["therm_sweeps"] < r["therm_target"]:
            prog = f"therm {r['therm_sweeps']}/{r['therm_target']} sw"
        else:
            pct = 100.0 * r["sweeps"] / r["sweeps_target"]
            prog = f"{pct:5.1f}% ({r['sweeps']}/{r['sweeps_target']} sw)"
        label = {"start": "start  ", "done": "DONE   ", "stopped": "paused "}.get(event, "")
        rate = r["rate_sweeps_per_s"]
        speed = f" {rate:.3g} sw/s" if rate else ""
        eta = f", ETA {_fmt_duration(r['eta_s'])}" if event == "chunk" and r["eta_s"] else ""
        frac, eta_all = self.overall()
        when = ""
        if eta_all:
            when = " (" + (datetime.now() + timedelta(seconds=eta_all)).strftime("%a %H:%M") + ")"
        return (
            f"{head}  {label}{prog}{speed}{eta}  | all {100 * frac:.1f}%, "
            f"ETA {_fmt_duration(eta_all)}{when}"
        )

    def write(self) -> None:
        frac, eta = self.overall()
        status = {
            "name": self.name,
            "pid": os.getpid(),
            "workers": self.workers,
            "started": datetime.fromtimestamp(self.started).strftime("%Y-%m-%d %H:%M:%S"),
            "updated": _now(),
            "fraction_done": round(frac, 6),
            "eta_s": eta,
            "eta_at": (
                (datetime.now() + timedelta(seconds=eta)).strftime("%Y-%m-%d %H:%M:%S")
                if eta is not None
                else None
            ),
            "chains": {
                k: {f: v for f, v in r.items() if f != "cost"} for k, r in self.rows.items()
            },
            **self.extra,
        }
        atomic_write_text(self.path, json.dumps(to_jsonable(status), indent=1) + "\n")


class RunLock:
    """Exclusive lock on a run directory (POSIX only), so two runs never share chains."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / ".lock"
        self.fh = None

    def __enter__(self):
        self.fh = open(self.path, "a+")  # held for the lifetime of the run
        try:
            import fcntl
        except ImportError:  # Windows
            return self
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.fh.close()
            raise LockedError(
                f"another 'run' is active on {self.path.parent} (lock {self.path})"
            ) from None
        return self

    def __exit__(self, *exc):
        self.fh.close()


_QUEUE = None
_PARENT = None


def _worker_init(q, parent: int) -> None:
    global _QUEUE, _PARENT
    _QUEUE, _PARENT = q, parent
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process handles Ctrl-C


def _emit_to_queue(msg: dict) -> None:
    _QUEUE.put(msg)


def _chain_job(job) -> dict:
    chain, path, opts = job
    try:
        return advance_chain(chain, Path(path), emit=_emit_to_queue, parent=_PARENT, **opts)
    except Exception:
        _QUEUE.put({"event": "error", "chain": chain.name, "error": traceback.format_exc()})
        raise


def _drain(q, monitor: Monitor, timeout: float) -> None:
    try:
        msg = q.get(timeout=timeout)
    except queue.Empty:
        return
    while True:
        monitor.handle(msg)
        try:
            msg = q.get_nowait()
        except queue.Empty:
            return


def _run_parallel(jobs: list, workers: int, monitor: Monitor) -> list[str]:
    ctx = mp.get_context()
    q = ctx.Queue()
    pool = ctx.Pool(workers, initializer=_worker_init, initargs=(q, os.getpid()))
    try:
        # the pool hands out tasks in submission order: longest first
        results = [(job[0].name, pool.apply_async(_chain_job, (job,))) for job in jobs]
        pool.close()
        while not all(r.ready() for _, r in results):
            _drain(q, monitor, timeout=1.0)
        pool.join()
        _drain(q, monitor, timeout=0.5)
    except BaseException:
        pool.terminate()  # workers die at once; their last checkpoints are intact
        pool.join()
        raise
    failed = []
    for name, r in results:
        try:
            r.get()
        except Exception:
            failed.append(name)
    return failed


def _run_serial(jobs: list, monitor: Monitor) -> list[str]:
    failed = []
    for chain, path, opts in jobs:
        try:
            advance_chain(chain, path, emit=monitor.handle, **opts)
        except Exception:
            monitor.handle({"event": "error", "chain": chain.name, "error": traceback.format_exc()})
            failed.append(chain.name)
    return failed


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    chains = chains_of(cfg)
    backend = getattr(args, "backend", "cpu")
    if backend == "cuda":
        import e13_gpu

        try:
            chains = e13_gpu.cuda_chains(chains)  # checks the config and the device
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    run_dir = Path(args.out) / cfg["name"]
    (run_dir / "chains").mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir):
        for stale in [*run_dir.glob("chains/*.part.npz"), *run_dir.glob("*.tmp")]:
            stale.unlink()  # left by a run killed while writing
        # refuse foreign data before anything is computed or written
        progress = {}
        for c in chains:
            path = chain_path(run_dir, c)
            if path.exists():
                meta = read_meta(path)
                check_identity(c, meta, path, strict=True)
                progress[c.name] = meta["progress"]
        known = {chain_path(run_dir, c).name for c in chains}
        extra = sorted(p.name for p in (run_dir / "chains").glob("*.npz") if p.name not in known)
        if extra:
            print(
                f"note: {len(extra)} chain files are not in this config and are left alone: {extra[:5]}"
            )
        atomic_write_text(run_dir / "config.json", json.dumps(cfg, indent=1) + "\n")

        def remaining(c: Chain) -> float:
            pr = progress.get(c.name, {})
            left = max(0, c.therm_steps - pr.get("therm_steps", 0)) + max(
                0, c.target_meas - pr.get("meas", 0)
            )
            return left * c.every * c.cost_per_sweep

        pending = sorted((c for c in chains if remaining(c) > 0), key=remaining, reverse=True)
        workers = args.workers if args.workers is not None else default_workers()
        workers = max(1, min(int(workers), len(pending) or 1))
        if backend == "cuda":
            workers = 1  # one process drives the GPU
        monitor = Monitor(run_dir, cfg, chains, progress, workers)
        if backend == "cuda":
            monitor.extra = {"backend": backend}
        monitor.write()
        total = sum(remaining(c) for c in pending)
        how = f"{workers} worker(s)" if backend == "cpu" else f"{backend} backend"
        banner(
            f"{NAME} run '{cfg['name']}': {len(chains)} chains, {len(pending)} to run "
            f"({total:.3g} site updates), {how} -> {run_dir}"
        )
        if not pending:
            print("all chains are complete")
            return 0
        opts = {
            "chunk_seconds": 60.0 * args.chunk_minutes,
            "chunk_sweeps": args.chunk_sweeps,
            "max_chunks": args.max_chunks,
        }
        jobs = [(c, chain_path(run_dir, c), opts) for c in pending]
        try:
            if backend == "cuda":
                failed = e13_gpu.run_cuda(sys.modules[__name__], jobs, monitor)
            elif workers == 1:
                failed = _run_serial(jobs, monitor)
            else:
                failed = _run_parallel(jobs, workers, monitor)
        except KeyboardInterrupt:
            monitor.write()
            print(
                f"\n{_now()}  interrupted: finished chunks are saved; run the same command to resume"
            )
            return 130
        monitor.write()
    left = [n for n, r in monitor.rows.items() if r["state"] != "done"]
    if failed:
        print(f"{_now()}  {len(failed)} chain(s) failed: {failed}")
        return 1
    print(
        f"{_now()}  {'all chains complete' if not left else f'{len(left)} chain(s) not finished yet'}"
    )
    return 0


# ---------------------------------------------------------------------------
# analysis: reweighting ensembles
# ---------------------------------------------------------------------------
def _block_masks(energies, n_blocks: int, b: int) -> list[np.ndarray]:
    """The masks of SizeData.replicates: block ``b`` of every run left out."""
    keep = []
    for e in energies:
        n = len(e)
        size = n // n_blocks
        start = n - size * n_blocks  # drop the oldest remainder
        mask = np.zeros(n, dtype=bool)
        mask[start:] = True
        mask[start + b * size : start + (b + 1) * size] = False
        keep.append(mask)
    return keep


class _LazyReplicates:
    """Jackknife ensembles rebuilt on every pass, so only one is in memory at a time."""

    def __init__(self, data: SizeData):
        self.data = data

    def __len__(self) -> int:
        return self.data.n_blocks

    def __iter__(self):
        d = self.data
        for b in range(d.n_blocks):
            # Root finders keep the function they were given in a reference cycle
            # (scipy's brentq wraps it in a self-referencing closure), and with it the
            # ensemble: earlier replicates are only freed by the cycle collector, which
            # does not run by itself here because few Python objects are allocated.
            gc.collect()
            yield d._build(_block_masks(d.energy, d.n_blocks, b), block=b)


class _SolvedHistogram(MultiHistogram):
    """``MultiHistogram`` that can be given the free energies of an earlier, identical build.

    ``solution = (free energies, converged)`` as found by that build; the Newton
    iterations, the expensive part of a rebuilt jackknife replicate, are then skipped.
    """

    def __init__(self, energies, betas, observables=None, inefficiency=None, solution=None):
        self._solution = solution
        super().__init__(energies, betas, observables, inefficiency)

    def solve(self, *args, **kwargs):
        if self._solution is None:
            return super().solve(*args, **kwargs)
        self._fs, self.converged = self._solution
        return self.f


class J1J2Data(SizeData):
    """``SizeData`` with the observables of this study.

    Keys: ``e``, ``c`` (as in :func:`critmc.reweight.observables_from_weights`),
    ``U2`` (Binder ratio of the two-component stripe order parameter,
    :func:`critmc.reweight.binder_ratio` with n = 2), ``V`` (energy cumulant,
    :func:`critmc.reweight.energy_cumulant`) and ``negV = -V``, so that
    :func:`critmc.fss.peak` finds the minimum of ``V`` and
    :func:`critmc.fss.binder_crossing` the crossings of ``U2``.  Only ``m2`` is
    stored per sample (``m4 = m2^2``); with ``lazy`` the jackknife ensembles are
    rebuilt for every estimator instead of being cached (only their free energies
    are kept, so a rebuild does not solve the MBAR equations again).
    """

    lazy = False
    BASE_KEYS = ("e", "c")
    KEYS = ("e", "c", "U2", "V", "negV")

    def _build(self, keep, block=None):
        def sel(a, i):
            return a if keep is None else a[keep[i]]

        energies = [sel(e, i) for i, e in enumerate(self.energy)]
        obs = [{"m2": sel(m, i)} for i, m in enumerate(self.m2)]
        if block is None:
            return MultiHistogram(energies, self.betas, obs, self.inefficiency)
        solved = self.__dict__.setdefault("_solved", {})  # block -> (free energies, converged)
        mh = _SolvedHistogram(energies, self.betas, obs, self.inefficiency, solved.get(block))
        solved.setdefault(block, (mh._fs, mh.converged))
        return mh

    def compact(self) -> None:
        """Drop the per-chain copies of the series: use views of the full ensemble's arrays."""
        full = self.full
        cuts = np.cumsum([len(e) for e in self.energy])[:-1]
        self.energy = np.split(full.energy, cuts)
        self.m2 = np.split(full.obs["m2"], cuts)

    @property
    def replicates(self):
        if self.lazy:
            return _LazyReplicates(self)
        return SizeData.replicates.fget(self)

    def replicate_values(self, fn):
        if not self.lazy:
            return super().replicate_values(fn)
        full, reps = fn(self.full), []
        for b in range(self.n_blocks):  # each ensemble is freed before the next one is built
            mh = self._build(_block_masks(self.energy, self.n_blocks, b), block=b)
            reps.append(fn(mh))
            del mh
            gc.collect()  # fn may have left the ensemble in a reference cycle (see above)
        return full, reps

    def observables(self, beta, mh=None, keys=None):
        mh = self.full if mh is None else mh
        keys = self.KEYS if keys is None else tuple(keys)
        unknown = [k for k in keys if k not in self.KEYS]
        if unknown:
            raise KeyError(f"no observable {unknown}; have {self.KEYS}")
        w = mh.weights(beta)
        base = [k for k in keys if k in self.BASE_KEYS]
        out = {}
        if base:
            out = observables_from_weights(w, mh.energy, None, None, None, beta, self.n_sites, base)
        if "U2" in keys:
            m2 = mh.obs["m2"]
            out["U2"] = binder_ratio(m2, m2 * m2, 2, weights=w)
        if "V" in keys or "negV" in keys:
            v = energy_cumulant(mh.energy, weights=w)
            out["V"], out["negV"] = v, -v
        return out


# ---------------------------------------------------------------------------
# analysis: energy histograms
# ---------------------------------------------------------------------------
class EnergyBins:
    """Bins of width ``width`` in the total energy E, reported per site.

    Edges sit at ``(n + 1/2 + EDGE_SHIFT) * width``.  With ``width`` a multiple of
    the energy quantum ``4 |J1|``, every bin contains the same number of points
    of the grid of attainable energies ``4 (J1 Z + J2 Z)``.
    """

    def __init__(self, width: float, n_sites: int):
        self.width = float(width)
        self.n_sites = int(n_sites)
        self.origin = (0.5 + EDGE_SHIFT) * self.width

    def index(self, energy) -> tuple[np.ndarray, int]:
        idx = np.floor((np.asarray(energy, dtype=np.float64) - self.origin) / self.width)
        idx = idx.astype(np.int64)
        lo = int(idx.min())
        return idx - lo, lo

    def density(self, index: tuple[np.ndarray, int], weights) -> tuple[np.ndarray, np.ndarray]:
        """``(e, P(e))``: bin centres per site and the normalised density per unit e."""
        k, lo = index
        mass = np.bincount(k, weights=weights)
        centres = (self.origin + (lo + np.arange(len(mass)) + 0.5) * self.width) / self.n_sites
        return centres, mass / (mass.sum() * self.width / self.n_sites)


def _smooth(p: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing over bins (normalised at the ends)."""
    half = min(int(np.ceil(3 * sigma)), (len(p) - 1) // 2)
    if sigma <= 0 or half < 1:
        return p
    kern = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    return np.convolve(p, kern, mode="same") / np.convolve(np.ones_like(p), kern, mode="same")


def detect_split(e, p, smooth_bins: float, min_barrier: float = MIN_BARRIER) -> float | None:
    """Energy of the valley between the two highest maxima of the smoothed ``p``, or None.

    Maxima lower than 5 % of the highest one are ignored; the histogram counts as
    bimodal if the valley lies at least ``min_barrier`` (in ln P) below the lower peak.
    """
    s = _smooth(np.asarray(p, dtype=np.float64), smooth_bins)
    if len(s) < 5 or s.max() <= 0:
        return None
    i = np.arange(1, len(s) - 1)
    is_max = (s[i] > s[i - 1]) & (s[i] >= s[i + 1]) & (s[i] >= 0.05 * s.max())
    tops = i[is_max]
    if len(tops) < 2:
        return None
    i1, i2 = np.sort(tops[np.argsort(s[tops])[-2:]])
    v = i1 + int(np.argmin(s[i1 : i2 + 1]))
    low = min(s[i1], s[i2])
    if s[v] > 0 and np.log(low / s[v]) < min_barrier:
        return None
    return float(e[v])


def _parabola(x, y, i: int) -> tuple[float, float]:
    """Extremum of the parabola through ``(x, y)[i - 1 : i + 2]`` (``x`` equally spaced)."""
    if 0 < i < len(y) - 1 and np.all(np.isfinite(y[i - 1 : i + 2])):
        d = y[i - 1] - 2.0 * y[i] + y[i + 1]
        if d != 0:
            t = 0.5 * (y[i - 1] - y[i + 1]) / d
            if abs(t) <= 0.5 + 1e-9:
                return float(x[i] + t * (x[1] - x[0])), float(
                    y[i] - 0.25 * (y[i - 1] - y[i + 1]) * t
                )
    return float(x[i]), float(y[i])


def double_peak(e, p, split: float) -> dict | None:
    """Peaks of ``p`` below and above ``split`` and the lowest point between them.

    Positions and ``ln p`` are refined by parabolic interpolation of ``ln p``.
    Returns None if either side is empty or the peaks are adjacent.
    """
    e = np.asarray(e, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    pos = p > 0
    low, high = pos & (e < split), pos & (e >= split)
    if not low.any() or not high.any():
        return None
    i_lo = int(np.argmax(np.where(low, p, -1.0)))
    i_hi = int(np.argmax(np.where(high, p, -1.0)))
    if i_hi - i_lo < 2:
        return None
    i_min = i_lo + 1 + int(np.argmin(p[i_lo + 1 : i_hi]))
    with np.errstate(divide="ignore"):
        y = np.log(p)
    e_lo, y_lo = _parabola(e, y, i_lo)
    e_hi, y_hi = _parabola(e, y, i_hi)
    e_min, y_min = _parabola(e, y, i_min)
    return {
        "e_minus": e_lo,
        "e_plus": e_hi,
        "ln_p_minus": y_lo,
        "ln_p_plus": y_hi,
        "e_min": e_min,
        "ln_p_min": y_min,
    }


def equal_height_beta(
    density_at, split: float, bracket, near: float | None = None, n_scan: int = 25
):
    """Inverse temperature in ``bracket`` at which the two peaks of ``P(e)`` are equally high.

    ``density_at(beta) -> (e, P)``.  Among several solutions the one closest to
    ``near`` is returned (default: the middle of the bracket); None if there is none.
    """

    def f(b):
        dp = double_peak(*density_at(b), split)
        return np.nan if dp is None else dp["ln_p_minus"] - dp["ln_p_plus"]

    def solve(a, b, fa, fb):
        if not (np.isfinite(fa) and np.isfinite(fb)) or np.sign(fa) == np.sign(fb):
            return None
        try:
            return float(brentq(f, a, b, xtol=1e-13))
        except (ValueError, RuntimeError):
            return None

    lo, hi = float(bracket[0]), float(bracket[1])
    if near is not None:  # replicates: look next to the solution of the full ensemble first
        h = 2.0 * (hi - lo) / (n_scan - 1)
        a, b = max(lo, near - h), min(hi, near + h)
        root = solve(a, b, f(a), f(b))
        if root is not None:
            return root
    grid = np.linspace(lo, hi, n_scan)
    vals = np.array([f(b) for b in grid])
    ok = np.isfinite(vals[:-1]) & np.isfinite(vals[1:]) & (np.sign(vals[:-1]) != np.sign(vals[1:]))
    cells = np.flatnonzero(ok)
    if cells.size == 0:
        return None
    target = 0.5 * (lo + hi) if near is None else near
    i = int(cells[np.argmin(np.abs(0.5 * (grid[cells] + grid[cells + 1]) - target))])
    return solve(grid[i], grid[i + 1], vals[i], vals[i + 1])


def _mean_std(e, w) -> tuple[float, float]:
    m = float(w @ e)
    return m, float(np.sqrt(max(w @ (e * e) - m * m, 0.0)))


def histogram_analysis(data: J1J2Data, bins: EnergyBins, window, beta_c: float) -> dict:
    """Bimodality of P(e) and, if bimodal, equal-height diagnostics with jackknife errors."""
    full = data.full
    index = bins.index(full.energy)
    w_c = full.weights(beta_c)
    e_c, p_c = bins.density(index, w_c)
    _, sd = _mean_std(full.energy / data.n_sites, w_c)
    width_e = bins.width / bins.n_sites
    split = detect_split(e_c, p_c, smooth_bins=max(1.0, 0.1 * sd / width_e))
    rec = {
        "bin_width_E": bins.width,
        "bin_width_e": width_e,
        "bimodal": False,
        "T_source": "C_peak",
        "T": 1.0 / beta_c,
        "split_e": split,
        "P_C_peak": _curve(1.0 / beta_c, e_c, p_c),
        "P_equal_height": None,
    }
    keys = ("T", "e_minus", "e_plus", "delta_e", "delta_F", "delta_F_over_L", "e_valley")
    for k in keys[1:]:
        rec[k] = rec["d" + k] = None
    rec["dT"] = rec["bins_per_sigma"] = None
    if split is None:
        return rec
    L = data.L

    def solve_at(mh, near):
        idx = bins.index(mh.energy)
        b_eq = equal_height_beta(lambda b: bins.density(idx, mh.weights(b)), split, window, near)
        if b_eq is None:
            return None, None
        return b_eq, double_peak(*bins.density(idx, mh.weights(b_eq)), split)

    b_full, _ = solve_at(full, beta_c)
    if b_full is None:  # bimodal, but no equal-height point inside the window
        rec["bimodal"] = True
        rec["note"] = "no equal-height temperature inside the reliable window; P(e) at the C peak"
        dp = double_peak(e_c, p_c, split)
        if dp is not None:
            rec.update(_peak_summary(dp, L, min_side=True))
        return rec

    def estimator(mh):
        b_eq, dp = solve_at(mh, b_full)
        if dp is None:
            return np.full(len(keys), np.nan)
        s = _peak_summary(dp, L)
        return np.array([1.0 / b_eq] + [s[k] for k in keys[1:]])

    full_v, reps = data.replicate_values(estimator)
    reps = np.asarray(reps)
    value, err = _jackknife(full_v, reps)
    rec.update(bimodal=True, T_source="equal_height")
    rec["replicate_failures"] = int(np.sum(~np.isfinite(reps).all(axis=1)))
    for k, v, dv in zip(keys, value, err):
        rec[k], rec["d" + k] = float(v), float(dv)
    rec["bimodal"] = bool(full_v[4] > 0)  # the valley must lie below the peaks
    w_eq = full.weights(b_full)
    e_eq, p_eq = bins.density(index, w_eq)
    rec["P_equal_height"] = _curve(1.0 / b_full, e_eq, p_eq)
    rec["bins_per_sigma"] = _bins_per_sigma(full.energy / data.n_sites, w_eq, split, width_e)
    return rec


def _bins_per_sigma(e, w, split: float, width_e: float) -> float:
    """Width of the narrower phase peak (std of e on its side of ``split``) in bins.

    Peak and valley positions are arg-max/arg-min of a noisy histogram (non-smooth
    statistics), whose jackknife errors are only roughly right and fail for bins
    that are too narrow.  For two Gaussians of 200k samples (12 seeds): at 3.2 bins
    per peak width the pulls of T_eq and Delta F had rms 1.2 and 1.4 (Delta F biased
    low by ~0.6 sigma); at 13 bins per width they reached 8.  Re-run with another
    ``--bin-quanta`` to check that the results do not depend on the binning.
    """
    out = []
    for side in (e < split, e >= split):
        ws = w[side].sum()
        if ws <= 0:
            return float("nan")
        m = w[side] @ e[side] / ws
        out.append(np.sqrt(max(w[side] @ (e[side] - m) ** 2 / ws, 0.0)) / width_e)
    return float(min(out))


def _peak_summary(dp: dict, L: int, min_side: bool = False) -> dict:
    """Latent-heat proxy and barrier; ``min_side`` measures from the lower peak."""
    top = (
        min(dp["ln_p_minus"], dp["ln_p_plus"])
        if min_side
        else 0.5 * (dp["ln_p_minus"] + dp["ln_p_plus"])
    )
    d_f = top - dp["ln_p_min"]
    return {
        "e_minus": dp["e_minus"],
        "e_plus": dp["e_plus"],
        "delta_e": dp["e_plus"] - dp["e_minus"],
        "delta_F": d_f,
        "delta_F_over_L": d_f / L,
        "e_valley": dp["e_min"],
    }


def _curve(T: float, e, p, rel: float = 1e-8) -> dict:
    keep = p > rel * p.max()
    lo, hi = np.flatnonzero(keep)[[0, -1]]
    return {"T": T, "e": e[lo : hi + 1], "P": p[lo : hi + 1]}


# ---------------------------------------------------------------------------
# analysis: driver
# ---------------------------------------------------------------------------
def _est(e, beta_to_T: bool = False) -> tuple[float, float]:
    v, d = float(e.value), float(e.error)
    if beta_to_T:
        return 1.0 / v, d / (v * v)
    return v, d


def _chain_record(chain: Chain, path: Path, meta: dict | None) -> dict:
    """Record of a chain from the metadata of its file (None: no file), identity-checked."""
    rec = {
        "name": chain.name,
        "g": chain.g,
        "L": chain.L,
        "T": chain.T,
        "every": chain.every,
        "n_meas_target": chain.target_meas,
        "sweeps_target": chain.sweeps,
    }
    if meta is None:
        rec.update(status="missing", n_meas=0, sweeps_done=0)
        return rec
    check_identity(chain, meta, path)
    pr = meta["progress"]
    n = min(int(pr["meas"]), chain.target_meas)
    therm_done = pr["therm_steps"] >= chain.therm_steps
    status = (
        "thermalizing" if not therm_done else ("complete" if n >= chain.target_meas else "partial")
    )
    rec.update(status=status, n_meas=n, sweeps_done=n * chain.every, updated=meta.get("updated"))
    return rec


def scan_chain(chain: Chain, run_dir: Path) -> dict:
    """Chain record without reading the measurements; refuses a file of another chain."""
    path = chain_path(run_dir, chain)
    return _chain_record(chain, path, read_meta(path) if path.exists() else None)


def read_chain(chain: Chain, run_dir: Path) -> tuple[dict, dict | None]:
    """Chain record and its measurements ``{A, B, Mx, My}`` as stored (small integers).

    The arrays are cut to the recorded number of measurements; None if nothing is
    recorded yet.  Record and arrays come from one open file, so they belong together
    even while a ``run`` is rewriting the chain.
    """
    path = chain_path(run_dir, chain)
    if not path.exists():
        return _chain_record(chain, path, None), None
    with np.load(path, allow_pickle=False) as data:
        rec = _chain_record(chain, path, json.loads(str(data["__meta__"])))
        n = rec["n_meas"]
        if n == 0:
            return rec, None
        arrays = {k: data[k][:n] for k in MEAS_KEYS}
    if any(len(v) != n for v in arrays.values()):
        raise RuntimeError(f"{path}: measurement count does not match its record")
    return rec, arrays


def chain_series(chain: Chain, arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(E, m2)`` per measurement (float64) from the stored integer sums."""
    energy = chain.J1 * arrays["A"] + chain.g * abs(chain.J1) * arrays["B"]  # J1 A + J2 B
    m2 = arrays["Mx"].astype(np.float64)  # exact: |Mx|, |My| <= N and N^2 << 2^53
    m2 *= m2
    my = arrays["My"].astype(np.float64)
    my *= my
    m2 += my
    m2 /= float(chain.n_sites) ** 2
    return energy, m2


def load_chain(chain: Chain, run_dir: Path) -> tuple[dict, tuple | None]:
    """Chain record and its ``(E, m2)`` series (None if nothing is recorded yet)."""
    rec, arrays = read_chain(chain, run_dir)
    return rec, None if arrays is None else chain_series(chain, arrays)


def chain_diagnostics(energy, m2, every: int, n_blocks: int, neff_min: float) -> dict:
    ge = gamma_method(energy)
    gm = gamma_method(m2)
    n = len(energy)
    neff_e = n / (2.0 * ge.tau_int)
    neff_m = n / (2.0 * gm.tau_int)
    tau_max = max(ge.tau_int, gm.tau_int)
    return {
        "tau_E": ge.tau_int,
        "dtau_E": ge.dtau_int,
        "tau_m2": gm.tau_int,
        "dtau_m2": gm.dtau_int,
        "tau_E_sweeps": ge.tau_int * every,
        "tau_m2_sweeps": gm.tau_int * every,
        "tau_converged": bool(ge.converged and gm.converged),
        "n_eff_E": neff_e,
        "n_eff_m2": neff_m,
        "n_eff": min(neff_e, neff_m),
        "low_n_eff": bool(min(neff_e, neff_m) < neff_min),
        "block_over_tau": (n // n_blocks) / tau_max,
        "inefficiency": max(1.0, 2.0 * ge.tau_int),
    }


def analysis_window(data: SizeData, temps, margin: float) -> tuple[float, float]:
    """Reliable reweighting window in beta, cut to the simulated T range +- a margin.

    The margin is ``max(margin * mean T, half the T span)``.  Without the cut, small
    lattices (small energy fluctuations) would be extrapolated far outside the runs.
    """
    lo, hi = data.reliable_window()
    t_lo, t_hi = min(temps), max(temps)
    pad = max(margin * float(np.mean(temps)), 0.5 * (t_hi - t_lo))
    lo = max(lo, 1.0 / (t_hi + pad))
    hi = min(hi, 1.0 / max(t_lo - pad, 0.5 * t_lo))
    return lo, hi


def _at_edge(beta: float, window) -> bool:
    lo, hi = window
    return bool(min(beta - lo, hi - beta) < 0.01 * (hi - lo))


def analyze_size(g, L, items, args, ids=None) -> tuple[dict, J1J2Data]:
    """Analysis of one (g, L) from ``items = [(chain, E, m2, diagnostics)]``.

    ``ids`` name the chains in the record (default: the chain names).  ``items`` is
    emptied: the series live on in the returned data only, without a second copy.
    """
    chains = [c for c, _, _, _ in items]
    n = L * L
    data = J1J2Data(
        L=L,
        n_sites=n,
        betas=np.array([c.beta for c in chains]),
        energy=[e for _, e, _, _ in items],
        absm=[],
        m2=[m for _, _, m, _ in items],
        m4=[],
        n_blocks=args.blocks,
        inefficiency=[d["inefficiency"] for _, _, _, d in items],
    )
    items.clear()
    data.compact()
    n_tot = sum(len(e) for e in data.energy)
    data.lazy = 48.0 * n_tot * (args.blocks + 1) > 0.5e9 * args.cache_gb  # two sizes may be alive
    window = analysis_window(data, [c.T for c in chains], args.t_margin)
    rec = {
        "g": g,
        "L": L,
        "N": n,
        "chains": [c.name for c in chains] if ids is None else list(ids),
        "T_runs": [c.T for c in chains],
        "n_meas": [len(e) for e in data.energy],
        "window_T": [1.0 / window[1], 1.0 / window[0]],
        "lazy_replicates": bool(data.lazy),
    }
    # curves of U, V and C on a grid uniform in T, from one pass over the ensembles
    temps = np.linspace(1.0 / window[1], 1.0 / window[0], args.grid)
    grid = 1.0 / temps

    def curves(mh):
        return np.array(
            [
                [o["U2"], o["V"], o["c"]]
                for o in (data.observables(b, mh, ("U2", "V", "c")) for b in grid)
            ]
        )

    full, reps = data.replicate_values(curves)
    val, err = _jackknife(full, reps)
    rec["curves"] = {
        "T": temps,
        "U": val[:, 0],
        "dU": err[:, 0],
        "V": val[:, 1],
        "dV": err[:, 1],
        "C": val[:, 2],
        "dC": err[:, 2],
    }
    pc = peak(data, "c", window)
    t, dt = _est(pc["beta"], beta_to_T=True)
    rec["C_peak"] = {
        "T": t,
        "dT": dt,
        "C": pc["c"].value,
        "dC": pc["c"].error,
        "at_edge": _at_edge(pc["beta"].value, window),
    }
    pv = peak(data, "negV", window)
    t, dt = _est(pv["beta"], beta_to_T=True)
    v_min = -pv["negV"].value
    rec["V_min"] = {
        "T": t,
        "dT": dt,
        "V": v_min,
        "dV": pv["negV"].error,
        "two_thirds_minus_V": 2.0 / 3.0 - v_min,
        "at_edge": _at_edge(pv["beta"].value, window),
    }
    bins = EnergyBins(args.bin_quanta * 4.0 * abs(chains[0].J1), n)
    rec["histogram"] = {
        "bin_quanta": args.bin_quanta,
        **histogram_analysis(data, bins, window, pc["beta"].value),
    }
    return rec, data


def crossings(g, d1: J1J2Data, d2: J1J2Data, r1: dict, r2: dict, n_scan: int = 41) -> list[dict]:
    """All crossings of U2 between two sizes inside the overlap of their reliable windows."""
    lo = max(1.0 / r1["window_T"][1], 1.0 / r2["window_T"][1])
    hi = min(1.0 / r1["window_T"][0], 1.0 / r2["window_T"][0])
    base = {"g": g, "L1": d1.L, "L2": d2.L}
    if not lo < hi:
        return [{**base, "T": None, "note": "the reliable windows do not overlap"}]
    grid = np.linspace(lo, hi, n_scan)
    diff = np.array(
        [
            d1.observables(b, keys=("U2",))["U2"] - d2.observables(b, keys=("U2",))["U2"]
            for b in grid
        ]
    )
    finite = np.isfinite(diff[:-1]) & np.isfinite(diff[1:])
    cells = np.flatnonzero(finite & (np.sign(diff[:-1]) != np.sign(diff[1:])))
    if cells.size == 0:
        return [{**base, "T": None, "note": "no crossing inside the overlap of the windows"}]
    hint = np.mean([1.0 / r1["C_peak"]["T"], 1.0 / r2["C_peak"]["T"]])
    out = []
    for i in cells:
        try:
            cr = binder_crossing(d1, d2, (grid[i], grid[i + 1]), key="U2")
        except ValueError as exc:
            out.append(
                {**base, "T": None, "note": f"crossing near T = {1 / grid[i]:.6g} failed: {exc}"}
            )
            continue
        t, dt = _est(cr["beta"], beta_to_T=True)
        out.append({**base, "T": t, "dT": dt, "U": cr["U2"].value, "dU": cr["U2"].error})
    found = [c for c in out if c["T"] is not None]
    if found:
        best = min(found, key=lambda c: abs(1.0 / c["T"] - hint))
        for c in found:
            c["primary"] = c is best
            c["n_crossings"] = len(found)
    return out


# ---------------------------------------------------------------------------
# analysis: runs, groups and output files (shared with e13_fieldmix.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Run:
    """A run directory taking part in an analysis; its chains are checked against ``cfg``."""

    label: str
    cfg: dict
    run_dir: Path
    chains: tuple[Chain, ...]


@dataclass
class Member:
    """A chain of a run and its record in the analysis."""

    run: Run
    chain: Chain
    id: str  # the chain name; ``<run label>/<chain name>`` in a combined analysis
    rec: dict


@dataclass(frozen=True)
class Target:
    """Where an analysis writes: the run directory, or ``<out>/<NAME>`` for combined runs."""

    name: str
    out_dir: Path
    combined: bool
    tag: str = ""  # the (g, L) selection, part of the file names
    selection: dict | None = None

    @property
    def suffix(self) -> str:
        return f"_{self.tag}" if self.tag else ""

    def path(self, stem: str, ext: str) -> Path:
        return self.out_dir / f"{stem}{self.suffix}{ext}"

    @property
    def figure_stem(self) -> str:
        return f"e13_{self.name}{self.suffix}"


def describe_runs(runs: list[Run]) -> list[dict]:
    """The ``meta.runs`` entry of a combined analysis."""
    return [
        {
            "label": r.label,
            "name": r.cfg["name"],
            "seed": r.cfg["seed"],
            "run_dir": str(r.run_dir),
            "config": r.cfg,
        }
        for r in runs
    ]


def resolve_run(path: str | Path, out: str | Path) -> tuple[dict, Path]:
    """Config and run directory of ``path``: a config file, or a run directory."""
    path = Path(path)
    if path.is_dir():
        return load_config(path / "config.json"), path
    cfg = load_config(path)
    return cfg, Path(out) / cfg["name"]


def resolve_runs(paths, out: str | Path) -> list[Run]:
    """The runs of an analysis.  Runs with the same config name get labels ``name#1``, ..."""
    found = [resolve_run(p, out) for p in paths]
    dirs = [d.resolve() for _, d in found]
    for d in dirs:
        if dirs.count(d) > 1:
            raise ConfigError(
                f"run directory {d} is given more than once; its chains would be counted "
                "as independent data"
            )
    j1 = sorted({cfg["J1"] for cfg, _ in found})
    if len(j1) > 1:
        raise ConfigError(f"the runs have different J1 = {j1} and cannot be combined")
    names = [cfg["name"] for cfg, _ in found]
    runs = []
    for i, (cfg, run_dir) in enumerate(found):
        label = cfg["name"]
        if names.count(label) > 1:
            label = f"{label}#{names[: i + 1].count(label)}"
        runs.append(Run(label, cfg, run_dir, tuple(chains_of(cfg))))
    return runs


def _spec_number(text: str, what: str, kind):
    try:
        value = kind(text)
    except ValueError:
        raise ConfigError(f"--only: {what} = {text!r} is not a number") from None
    return value


def parse_only(specs) -> list[tuple[float | None, int | None]]:
    """``["g=0.56,L=128", "L=16"]`` -> ``[(0.56, 128), (None, 16)]``."""
    out = []
    for spec in specs or []:
        g = L = None
        for part in spec.split(","):
            key, sep, value = part.partition("=")
            key = key.strip()
            if not sep or key not in ("g", "L"):
                raise ConfigError(
                    f"--only {spec!r}: expected 'g=VALUE', 'L=VALUE' or 'g=VALUE,L=VALUE'"
                )
            if key == "g":
                g = _spec_number(value, "g", float)
            else:
                L = _spec_number(value, "L", int)
        out.append((g, L))
    return out


def _same_g(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def group_selection(args):
    """``(select(g, L) -> bool, tag, description)`` of ``--only``, ``--g`` and ``--L``."""
    only = parse_only(getattr(args, "only", None))
    gs = [float(g) for g in getattr(args, "g", None) or []]
    Ls = [int(L) for L in getattr(args, "L", None) or []]
    if not (only or gs or Ls):
        return (lambda g, L: True), "", None

    def select(g: float, L: int) -> bool:
        if only and not any(
            (sg is None or _same_g(sg, g)) and (sl is None or sl == L) for sg, sl in only
        ):
            return False
        if gs and not any(_same_g(x, g) for x in gs):
            return False
        return not Ls or L in Ls

    parts = []
    if only:
        parts.append(
            "+".join(
                "_".join(
                    ([f"g{g:.10g}"] if g is not None else []) + ([f"L{L}"] if L is not None else [])
                )
                for g, L in only
            )
        )
    if gs:
        parts.append("g" + "-".join(f"{g:.10g}" for g in gs))
    if Ls:
        parts.append("L" + "-".join(str(L) for L in Ls))
    description = {"only": [list(x) for x in only], "g": gs, "L": Ls}
    return select, "_".join(parts), description


def analysis_target(runs: list[Run], args) -> Target:
    """Output directory and file names: unchanged for one run, ``<out>/<NAME>`` otherwise."""
    _, tag, selection = group_selection(args)
    name = getattr(args, "name", None)
    if len(runs) == 1 and name is None:
        return Target(runs[0].cfg["name"], runs[0].run_dir, False, tag, selection)
    if name is None:
        name = "+".join(r.cfg["name"] for r in runs)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name):
        raise ConfigError(f"--name must be a plain file name (letters, digits, ._+-), got {name!r}")
    out_dir = Path(args.out) / name
    if out_dir.resolve() in [r.run_dir.resolve() for r in runs] or (out_dir / "chains").exists():
        raise ConfigError(
            f"the combined results would go to {out_dir}, which is a run directory; "
            "choose another --name or --out"
        )
    return Target(name, out_dir, True, tag, selection)


def scan_runs(runs: list[Run], select, combined: bool):
    """Records of all selected chains (file metadata only) and the members of every (g, L).

    Every chain file is checked against the config of its own run before anything
    is computed.  Groups come in order of first appearance.
    """
    records: list[dict] = []
    groups: dict[tuple[float, int], list[Member]] = {}
    for run in runs:
        for c in run.chains:
            if not select(c.g, c.L):
                continue
            rec = scan_chain(c, run.run_dir)
            rec["used"] = False
            cid = c.name
            if combined:
                cid = f"{run.label}/{c.name}"
                rec.update(run=run.label, id=cid)
            records.append(rec)
            groups.setdefault((c.g, c.L), []).append(Member(run, c, cid, rec))
    if not groups:
        raise ConfigError("the selection (--only, --g, --L) matches no (g, L) of the runs")
    return records, groups


def load_member(member: Member, min_meas: int) -> dict | None:
    """Measurements of a chain, or None if it has too few; brings its record up to date."""
    rec, arrays = read_chain(member.chain, member.run.run_dir)
    member.rec.update(rec)
    member.rec.pop("note", None)
    note_short_chains([member.rec], min_meas)
    return None if arrays is None or rec["n_meas"] < min_meas else arrays


def note_short_chains(records: list[dict], min_meas: int) -> None:
    for r in records:
        if 0 < r["n_meas"] < min_meas:
            r["note"] = f"only {r['n_meas']} measurements (< {min_meas}); not used"


class Memory:
    """Peak resident memory of the process, per group where the kernel can reset the mark."""

    def __init__(self):
        self.per_group = False

    def reset(self) -> None:
        gc.collect()
        try:
            Path("/proc/self/clear_refs").write_text("5")  # Linux: reset the peak RSS
            self.per_group = True
        except OSError:
            self.per_group = False

    @staticmethod
    def peak_mb() -> float | None:
        getrusage = getattr(resource, "getrusage", None)
        if getrusage is None:  # no usable ``resource`` module on this platform
            return None
        peak = getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024.0**2 if sys.platform == "darwin" else 1024.0)

    @staticmethod
    def now_mb() -> float | None:
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
        except (OSError, ValueError, IndexError):
            return None
        return pages * os.sysconf("SC_PAGE_SIZE") / 1024.0**2

    def report(self, what: str) -> None:
        peak, now = self.peak_mb(), self.now_mb()
        tail = "" if now is None else f", {now:.0f} MB now"
        if peak is None:
            print(f"  memory {what}: peak RSS n/a{tail}", flush=True)
            return
        scope = "for this group" if self.per_group else "since the start"
        print(f"  memory {what}: peak RSS {peak:.0f} MB {scope}{tail}", flush=True)


def usable_groups(groups: dict, min_meas: int) -> dict[float, list[int]]:
    """``{g: sorted L}`` of the groups with at least one usable chain, by the file metadata."""
    by_g: dict[float, list[int]] = defaultdict(list)
    for (g, L), members in groups.items():
        if any(m.rec["n_meas"] >= max(min_meas, 1) for m in members):
            by_g[g].append(L)
    return {g: sorted(Ls) for g, Ls in by_g.items()}


def banner_text(what: str, runs: list[Run], target: Target) -> str:
    if not target.combined:
        text = f"{what} '{target.name}' ({target.out_dir})"
    else:
        text = f"{what} '{target.name}' = {' + '.join(r.label for r in runs)} -> {target.out_dir}"
    return text + (f" [{target.tag}]" if target.tag else "")


def print_runs(runs: list[Run], target: Target) -> None:
    if target.combined:
        for r in runs:
            print(
                f"  run {r.label}: seed {r.cfg['seed']}, {len(r.chains)} chains, {r.run_dir}",
                flush=True,
            )


def group_sources(members: list[Member]) -> list[dict]:
    """The used chains of a group, run by run (for the reports of combined analyses)."""
    out: dict[str, dict] = {}
    for m in members:
        if m.rec.get("used"):
            row = out.setdefault(m.run.label, {"run": m.run.label, "T": [], "n_meas": []})
            row["T"].append(m.chain.T)
            row["n_meas"].append(m.rec["n_meas"])
    return list(out.values())


def cmd_analyze(args) -> int:
    started = time.time()
    runs = resolve_runs(args.runs, args.out)
    target = analysis_target(runs, args)
    select = group_selection(args)[0]
    min_meas = args.min_meas if args.min_meas is not None else 10 * args.blocks
    banner(banner_text(f"{NAME} analyze", runs, target))
    print_runs(runs, target)
    records, groups = scan_runs(runs, select, target.combined)
    by_g = usable_groups(groups, min_meas)
    skipped = [m.rec for (g, L), ms in groups.items() if L not in by_g.get(g, []) for m in ms]
    note_short_chains(records, min_meas)
    if skipped:
        print("  chains of groups without usable data:")
        _print_chains(skipped)

    memory = Memory()
    sizes, cross = [], []
    for g, Ls in by_g.items():
        banner(f"g = {g:g}")
        alive: dict[int, tuple[dict, J1J2Data]] = {}
        for L in Ls:
            memory.reset()
            members = groups[(g, L)]
            items, ids = [], []
            for m in members:
                arrays = load_member(m, min_meas)
                if arrays is None:
                    continue
                series = chain_series(m.chain, arrays)
                del arrays
                diag = chain_diagnostics(*series, m.chain.every, args.blocks, args.neff_min)
                m.rec.update(diag, used=True)
                items.append((m.chain, *series, diag))
                ids.append(m.id)
            _print_chains([m.rec for m in members])
            if not items:  # the files changed since they were scanned
                continue
            rec, data = analyze_size(g, L, items, args, ids)
            if target.combined:
                rec["runs"] = group_sources(members)
            rec["chains_not_used"] = [m.id for m in members if m.id not in rec["chains"]]
            rec["partial"] = bool(rec["chains_not_used"]) or any(
                m.rec["status"] != "complete" for m in members if m.rec["used"]
            )
            sizes.append(rec)
            _print_size(rec)
            alive[L] = (rec, data)
            if L % 2 == 0 and L // 2 in alive:
                r1, d1 = alive.pop(L // 2)  # (L/2, L) is the only pair of L/2
                for cr in crossings(g, d1, data, r1, rec):
                    cross.append(cr)
                    _print_crossing(cr)
                del r1, d1
            for done in [s for s in alive if 2 * s not in Ls]:
                del alive[done]  # nothing left to pair with: free its ensembles
            del rec, data
            memory.report(f"g={g:g} L={L}")

    meta = {"experiment": NAME}
    if target.combined:
        meta.update(name=target.name, runs=describe_runs(runs), out_dir=str(target.out_dir))
    else:
        meta.update(config=runs[0].cfg, run_dir=str(runs[0].run_dir))
    if target.selection is not None:
        meta["selection"] = target.selection
    meta.update(
        created=_now(),
        critmc_version=critmc.__version__,
        numpy=np.__version__,
        blocks=args.blocks,
        bin_quanta=args.bin_quanta,
        energy_quantum_E=4.0 * abs(runs[0].cfg["J1"]),
        min_meas=min_meas,
        neff_min=args.neff_min,
        wall_time_s=round(time.time() - started, 1),
    )
    payload = {"meta": meta, "chains": records, "sizes": sizes, "crossings": cross}
    target.out_dir.mkdir(parents=True, exist_ok=True)
    out, summary = target.path("analysis", ".json"), target.path("summary", ".md")
    atomic_write_text(out, json.dumps(to_jsonable(payload), indent=1) + "\n")
    atomic_write_text(summary, summary_markdown(_report_cfg(runs, target), payload))
    print(f"\n  results -> {out}\n  summary -> {summary}")
    if not args.no_plots and sizes:
        for path in plot(target.figure_stem, sizes, target.out_dir):
            print(f"  figure  -> {path}")
    return 0


def _report_cfg(runs: list[Run], target: Target) -> dict:
    """What the reports need of the config(s): name, J1 and, for one run, the seed."""
    if not target.combined:
        return runs[0].cfg
    return {"name": target.name, "J1": runs[0].cfg["J1"]}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _fv(v, dv=None) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if dv is None or not np.isfinite(dv) or dv <= 1e-12 * abs(v):  # e.g. pinned to a window edge
        return f"{v:.6g}"
    return format_value(v, dv)


def _chain_flag(r: dict) -> str:
    flags = []
    if r["status"] != "complete":
        flags.append(r["status"])
    if r.get("low_n_eff"):
        flags.append("LOW N_eff")
    if r.get("used") and not r.get("tau_converged", True):
        flags.append("tau window not converged")
    if not r.get("used"):
        flags.append("not used")
    return ", ".join(flags)


def _print_chains(records: list[dict]) -> None:
    names = [r.get("id", r["name"]) for r in records]
    w = max([26, *map(len, names)])
    print(
        f"  {'chain':<{w}} {'status':>12} {'meas':>9} {'tau_E[sw]':>10} {'tau_m2[sw]':>11} {'N_eff':>8}"
    )
    for r, name in zip(records, names):
        tau_e = f"{r['tau_E_sweeps']:.4g}" if "tau_E_sweeps" in r else "-"
        tau_m = f"{r['tau_m2_sweeps']:.4g}" if "tau_m2_sweeps" in r else "-"
        neff = f"{r['n_eff']:.0f}" if "n_eff" in r else "-"
        flag = _chain_flag(r)
        print(
            f"  {name:<{w}} {r['status']:>12} {r['n_meas']:>9} {tau_e:>10} {tau_m:>11} {neff:>8}"
            f"{'  <- ' + flag if flag else ''}",
            flush=True,
        )


def _print_size(r: dict) -> None:
    c, v, h = r["C_peak"], r["V_min"], r["histogram"]
    line = (
        f"  L={r['L']:4d}: C/N max {_fv(c['C'], c['dC'])} at T={_fv(c['T'], c['dT'])}"
        f"{' (window edge)' if c['at_edge'] else ''};  2/3-V_min {_fv(v['two_thirds_minus_V'], v['dV'])}"
        f" at T={_fv(v['T'], v['dT'])}"
    )
    if h["bimodal"]:
        line += (
            f";  bimodal at T={_fv(h['T'], h['dT'])}: de={_fv(h['delta_e'], h['ddelta_e'])}"
            f" dF={_fv(h['delta_F'], h['ddelta_F'])}"
        )
    else:
        line += ";  P(e) unimodal"
    print(line + ("  [partial]" if r["partial"] else ""), flush=True)


def _print_crossing(cr: dict) -> None:
    if cr["T"] is None:
        print(f"  ({cr['L1']},{cr['L2']}): {cr['note']}")
        return
    mark = "" if cr.get("primary", True) else "  (secondary)"
    print(
        f"  ({cr['L1']},{cr['L2']}): T* = {_fv(cr['T'], cr['dT'])}  U* = {_fv(cr['U'], cr['dU'])}{mark}"
    )


def selection_lines(meta: dict) -> list[str]:
    """Report lines naming the (g, L) selection of a partial analysis."""
    sel = meta.get("selection")
    if sel is None:
        return []
    parts = [
        "("
        + ", ".join(([f"g = {g:g}"] if g is not None else []) + ([f"L = {L}"] if L else []))
        + ")"
        for g, L in sel["only"]
    ]
    text = [" or ".join(parts)] if parts else []
    if sel["g"]:
        text.append("g in {" + ", ".join(f"{g:g}" for g in sel["g"]) + "}")
    if sel["L"]:
        text.append("L in {" + ", ".join(str(L) for L in sel["L"]) + "}")
    return [f"Only the groups with {' and '.join(text)} were analysed.", ""]


def runs_lines(meta: dict, groups: list[dict]) -> list[str]:
    """Report sections of a combined analysis: the runs, and the runs and chains of each group.

    ``groups``: records with ``g``, ``L`` and ``runs`` (see :func:`group_sources`); several
    records of one (g, L) are listed once.
    """
    runs = meta.get("runs")
    if runs is None:
        return []
    lines = [
        "## Runs",
        "",
        "Every chain was checked against the config of its own run; chains with the same (g, L) "
        "form one reweighting group, each chain a state of its own.",
        "",
        "| run | seed | directory |",
        "|---|---|---|",
    ]
    lines += [f"| {r['label']} | {r['seed']} | `{r['run_dir']}` |" for r in runs]
    lines += [
        "",
        "## Groups",
        "",
        "| g | L | run | chains | T | measurements |",
        "|---|---|---|---|---|---|",
    ]
    seen = set()
    for r in groups:
        if (r["g"], r["L"]) in seen:
            continue
        seen.add((r["g"], r["L"]))
        for src in r["runs"]:
            lines.append(
                f"| {r['g']:g} | {r['L']} | {src['run']} | {len(src['T'])} | "
                f"{', '.join(f'{t:g}' for t in src['T'])} | {sum(src['n_meas'])} |"
            )
    return [*lines, ""]


def summary_markdown(cfg: dict, payload: dict) -> str:
    meta = payload["meta"]
    runs = meta.get("runs")  # combined analysis of several runs
    seed = f"seed {cfg['seed']}" if runs is None else "the runs listed below"
    lines = [
        f"# E13 J1-J2 first-order diagnostics: `{cfg['name']}`",
        "",
        f"Analysed {meta['created']} (critmc {meta['critmc_version']}); {seed}, "
        f"J1 = {cfg['J1']:g}. Errors: jackknife over {meta['blocks']} blocks per chain through the "
        "MBAR reweighting. U = 2(1 - <m^4>/(2<m^2>^2)) of the stripe order parameter; "
        "C/N = beta^2 N(<e^2> - <e>^2); V = 1 - <E^4>/(3<E^2>^2). "
        f"P(e) bins: {meta['bin_quanta']} x 4|J1| in E. tau in sweeps.",
        "",
    ]
    lines += selection_lines(meta)
    lines += runs_lines(meta, payload["sizes"])
    lines += [
        "## Chains",
        "",
        f"{'| run ' if runs else ''}| g | L | T | status | meas | tau_E | tau_m2 | N_eff | flags |",
        f"{'|---' if runs else ''}|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["chains"]:
        lines.append(
            f"{'| ' + r['run'] + ' ' if runs else ''}"
            f"| {r['g']:g} | {r['L']} | {r['T']:g} | {r['status']} | {r['n_meas']} | "
            f"{_fv(r.get('tau_E_sweeps'), r.get('dtau_E', 0) * r['every'] if 'dtau_E' in r else None)} | "
            f"{_fv(r.get('tau_m2_sweeps'), r.get('dtau_m2', 0) * r['every'] if 'dtau_m2' in r else None)} | "
            f"{_fv(round(r['n_eff'])) if 'n_eff' in r else '-'} | {_chain_flag(r)} |"
        )
    lines += [
        "",
        "## Specific heat, energy cumulant and energy histogram",
        "",
        "| g | L | T(C max) | C/N max | T(V min) | 2/3 - V_min | P(e) | T(eq. height) | e_- | e_+ | Δe | ΔF | ΔF/L | bins/σ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["sizes"]:
        c, v, h = r["C_peak"], r["V_min"], r["histogram"]
        shape = "bimodal" if h["bimodal"] else "unimodal"
        if r["partial"]:
            shape += " (partial data)"
        lines.append(
            f"| {r['g']:g} | {r['L']} | {_fv(c['T'], c['dT'])}{'*' if c['at_edge'] else ''} | {_fv(c['C'], c['dC'])} | "
            f"{_fv(v['T'], v['dT'])}{'*' if v['at_edge'] else ''} | {_fv(v['two_thirds_minus_V'], v['dV'])} | {shape} | "
            f"{_fv(h['T'], h['dT']) if h['bimodal'] else '-'} | {_fv(h['e_minus'], h['de_minus'])} | "
            f"{_fv(h['e_plus'], h['de_plus'])} | {_fv(h['delta_e'], h['ddelta_e'])} | "
            f"{_fv(h['delta_F'], h['ddelta_F'])} | {_fv(h['delta_F_over_L'], h['ddelta_F_over_L'])} | "
            f"{_fv(h['bins_per_sigma'])} |"
        )
    lines += [
        "",
        "`*`: at the edge of the reliable reweighting window (the extremum may lie outside). "
        "bins/σ: bins per width of the narrower peak. Errors of e_±, ΔF are arg-max statistics: "
        "~20-40 % too small at ~3 bins/σ and far too small at ~13 in tests, so check ΔF "
        "against another --bin-quanta.",
        "",
        "## Binder-ratio crossings T*(L, 2L)",
        "",
        "| g | L | 2L | T* | U* | note |",
        "|---|---|---|---|---|---|",
    ]
    for cr in payload["crossings"]:
        if cr["T"] is None:
            lines.append(f"| {cr['g']:g} | {cr['L1']} | {cr['L2']} | - | - | {cr['note']} |")
            continue
        note = "" if cr.get("primary", True) else "secondary crossing"
        lines.append(
            f"| {cr['g']:g} | {cr['L1']} | {cr['L2']} | {_fv(cr['T'], cr['dT'])} | {_fv(cr['U'], cr['dU'])} | {note} |"
        )
    return "\n".join(lines) + "\n"


def plot(stem: str, sizes: list[dict], run_dir: Path) -> list[Path]:
    from critmc import plotting as P

    paths = []
    for g in dict.fromkeys(r["g"] for r in sizes):
        rows = sorted((r for r in sizes if r["g"] == g), key=lambda r: r["L"])[-8:]
        colors = P.ordinal_colors(len(rows)) if len(rows) <= 5 else P.CATEGORICAL[: len(rows)]
        fig, axes = P.figure(3, 1, width=3.4, height=2.7)
        for r, col in zip(rows, colors):
            cv = r["curves"]
            t = np.asarray(cv["T"])
            for ax, key in ((axes[0], "U"), (axes[1], "V")):
                y, dy = np.asarray(cv[key]), np.asarray(cv["d" + key])
                ax.plot(t, y, color=col, label=f"L = {r['L']}")
                ax.fill_between(t, y - dy, y + dy, color=col, alpha=0.25, linewidth=0)
            h = r["histogram"]
            curve = h["P_equal_height"] or h["P_C_peak"]
            axes[2].plot(
                curve["e"], curve["P"], color=col, label=f"L = {r['L']}, T = {curve['T']:.5g}"
            )
        axes[0].set_xlabel("T")
        axes[0].set_ylabel("U (stripe, n = 2)")
        axes[0].set_title(f"a  Binder ratio, g = {g:g}")
        axes[0].legend(fontsize=7.5)
        axes[1].set_xlabel("T")
        axes[1].set_ylabel("V = 1 - <E⁴>/3<E²>²")
        axes[1].set_title("b  Energy cumulant")
        axes[2].set_xlabel("energy per site e")
        axes[2].set_ylabel("P(e)")
        axes[2].set_title("c  P(e) at equal height (else C peak)")
        axes[2].legend(fontsize=7)
        paths.append(P.save(fig, run_dir / f"{stem}_g{g:g}.png"))
    return paths


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def add_run_arguments(p: argparse.ArgumentParser) -> None:
    """The runs of an analysis and the selection of (g, L) groups (also for e13_fieldmix.py)."""
    p.add_argument(
        "runs",
        nargs="+",
        metavar="RUN",
        help="config JSON file, or a run directory containing config.json; several runs are "
        "combined: chains with the same (g, L) form one reweighting group",
    )
    p.add_argument(
        "--name",
        default=None,
        help="write the results to <out>/NAME (default for several runs: their names joined by '+')",
    )
    p.add_argument(
        "--only",
        action="append",
        metavar="g=G,L=L",
        help="analyse only this (g, L) group ('g=G' or 'L=L' alone: all groups of that g or L); "
        "may be repeated. The output files then carry the selection in their names",
    )
    p.add_argument("--g", type=float, nargs="+", default=None, help="analyse only these g")
    p.add_argument("--L", type=int, nargs="+", default=None, help="analyse only these L")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="e13_j1j2.py",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Details: see the module docstring (python -c 'help(...)') or experiments/e13_configs/README.md",
    )
    sub = p.add_subparsers(dest="command", required=True)
    out_help = (
        "base output directory; data go to <out>/<name>/ (default $CRITMC_DATA, else %s)"
        % DEFAULT_OUT
    )

    r = sub.add_parser("run", help="run or resume the chains of a config")
    r.add_argument("config", help="config JSON file")
    r.add_argument("--out", default=None, help=out_help)
    r.add_argument("--workers", type=int, default=None, help="parallel chains (default: cores - 1)")
    r.add_argument("--chunk-minutes", type=float, default=3.0, help="wall time between checkpoints")
    r.add_argument(
        "--chunk-sweeps",
        type=int,
        default=None,
        help="fixed chunk length in sweeps (instead of minutes)",
    )
    r.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="pause every chain after this many chunks (dry runs, tests)",
    )
    r.add_argument(
        "--backend",
        choices=BACKENDS,
        default="cpu",
        help="cpu: one process per chain (default); cuda: all chains of a lattice size "
        "batched on one GPU (needs the 'cuda' extra, see experiments/e13_gpu.py)",
    )

    a = sub.add_parser("analyze", help="analyse whatever the chains of one or more runs recorded")
    add_run_arguments(a)
    a.add_argument("--out", default=None, help=out_help)
    a.add_argument("--blocks", type=int, default=32, help="jackknife blocks per chain")
    a.add_argument(
        "--bin-quanta", type=int, default=4, help="P(e) bin width in energy quanta 4|J1|"
    )
    a.add_argument("--grid", type=int, default=41, help="temperatures of the U, V, C curves")
    a.add_argument(
        "--t-margin",
        type=float,
        default=0.05,
        help="search extrema at most this fraction of T outside the simulated range",
    )
    a.add_argument(
        "--min-meas", type=int, default=None, help="shortest usable chain (default 10 x blocks)"
    )
    a.add_argument(
        "--neff-min", type=float, default=100.0, help="flag chains with fewer effective samples"
    )
    a.add_argument(
        "--cache-gb",
        type=float,
        default=2.0,
        help="memory for cached jackknife ensembles (else rebuilt)",
    )
    a.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    wants_help = "-h" in argv or "--help" in argv
    if not wants_help and all(a.startswith("-") or a.isdigit() for a in argv):
        # run_all.py calls every script with options such as --quick; E13 needs a config
        print(
            f"{NAME}: config-driven study; use 'run CONFIG' or 'analyze RUN [RUN ...]' (see --help). Nothing to do."
        )
        return 0
    args = build_parser().parse_args(argv)
    if args.out is None:
        args.out = str(default_out())
    try:
        return cmd_run(args) if args.command == "run" else cmd_analyze(args)
    except (ConfigError, StaleCacheError, LockedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
