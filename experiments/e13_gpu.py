"""E13 on a GPU: the ``--backend cuda`` runner of experiments/e13_j1j2.py.

    python experiments/e13_j1j2.py run CONFIG.json --backend cuda [--out DIR]

All chains of a config with the same lattice size L (and the same ``every``) form one
batch of :class:`critmc.kernels.j1j2_cuda.GpuJ1J2Batch`, each with its own
temperature, g, Philox key and sweep counter; the batches run one after the other,
the longest first.  Only ``"updates": "heatbath"`` is available: the four-colour
checkerboard heat bath, which is a different Markov chain from the typewriter heat
bath of the cpu backend (same stationary distribution; compare runs with
experiments/e13_compare.py).

The chain files are those of the cpu backend (``A, B, Mx, My`` in the same integer
types, the spins, counters), except that ``meta["chain"]`` also records ``backend``,
``rng`` (philox4x32-10) and ``algorithm``, and ``meta["rng"]`` holds the Philox key and
the number of sweeps done instead of a PCG64 state.  ``analyze`` and e13_fieldmix.py
read them unchanged; ``run`` refuses to continue a chain with the other backend.

Reproducibility.  Chain ``(g, L, T)`` uses the key ``chain_key(seed, g_index, L,
T_index)`` (the stream keys of the cpu backend), and the random numbers of a sweep
are a function of (key, site, sweep number) alone.  A chain therefore depends neither
on its batch nor on the chunking, and resuming from (spins, sweeps done) continues it
bit for bit.  After every chunk the device measurement of the final configuration is
checked against a host recomputation (CPU kernels) of the spins being checkpointed.

Chunks.  The first chunk of a session is a single measurement step (it compiles the
kernels and gives a first speed), the second aims at 20 s, the following ones at
``--chunk-minutes``; a chunk also ends when a chain of the batch reaches its target.
"""

from __future__ import annotations

import time
import traceback
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

import critmc
from critmc.io import load_npz
from critmc.kernels import j1j2_cuda
from critmc.sim import parse_updates

SUM_KEYS = j1j2_cuda.KEYS  # A, B, M, Mx, My
SECOND_CHUNK_S = 20.0
INSTALL_HINT = (
    "the cuda backend needs Numba CUDA and a CUDA device: pip install 'critmc[cuda]' "
    "(numba-cuda[cu12]) on a machine with an NVIDIA GPU and driver"
)


def cuda_chains(chains: list) -> list:
    """The chains of a config as cuda chains; ValueError if the backend cannot run them."""
    for c in chains:
        if parse_updates(c.updates) not in ([("heatbath", None)], [("heatbath", 1)]):
            raise ValueError(
                f'chain {c.name}: the cuda backend implements "updates": "heatbath" only '
                f"(four-colour checkerboard heat bath), got {c.updates!r}"
            )
        if c.L > j1j2_cuda.MAX_L:
            raise ValueError(f"chain {c.name}: the cuda backend supports L <= {j1j2_cuda.MAX_L}")
    problem = j1j2_cuda.cuda_problem()
    if problem is not None:
        raise ValueError(f"{INSTALL_HINT}. Here: {problem}")
    return [replace(c, backend="cuda") for c in chains]


class GpuChainState:
    """Host record of one chain of a batch: spins, measurements so far, counters."""

    def __init__(self, e13, chain, path: Path):
        self.e13 = e13
        self.chain = chain
        self.path = Path(path)
        self.dtype = e13.measurement_dtype(chain.L)
        self.key = j1j2_cuda.chain_key(chain.seed, *chain.keys)
        if self.path.exists():
            arrays, meta = load_npz(self.path)
            e13.check_identity(chain, meta, self.path, strict=True)
            rng = meta["rng"]
            if rng.get("bit_generator") != j1j2_cuda.RNG_NAME or tuple(rng["key"]) != self.key:
                raise RuntimeError(f"{self.path}: unexpected random number record {rng}")
            self.spins = arrays["spins"]
            self.meas = {k: arrays[k] for k in e13.MEAS_KEYS}
            self.progress = dict(meta["progress"])
            self.created = meta["created"]
            self.sweeps_done = int(rng["sweeps_done"])
            self.running = {k: int(meta["running"][k]) for k in SUM_KEYS}
            steps = self.progress["therm_steps"] + self.progress["meas"]
            if self.sweeps_done != steps * chain.every:
                raise RuntimeError(f"{self.path}: sweep counter does not match its progress")
            if any(len(v) != self.progress["meas"] for v in self.meas.values()):
                raise RuntimeError(f"{self.path}: measurement count does not match its record")
        else:
            if chain.start == "random":
                self.spins = j1j2_cuda.random_spins(chain.L, self.key)
            else:
                model = critmc.J1J2(chain.L, chain.g, J1=chain.J1)
                self.spins = model.initial_state(chain.start, None)
            self.meas = {k: np.empty(0, dtype=self.dtype) for k in e13.MEAS_KEYS}
            self.progress = {"therm_steps": 0, "meas": 0, "chunks": 0, "wall_s": 0.0}
            self.created = e13._now()
            self.sweeps_done = 0
            self.running = None

    @property
    def therm_left(self) -> int:
        return max(0, self.chain.therm_steps - self.progress["therm_steps"])

    @property
    def meas_left(self) -> int:
        return max(0, self.chain.target_meas - self.progress["meas"])

    @property
    def steps_left(self) -> int:
        return self.therm_left + self.meas_left

    @property
    def complete(self) -> bool:
        return self.steps_left == 0

    def absorb(self, series: dict, spins: np.ndarray, sums: dict, n: int, dt: float) -> None:
        """Take over ``n`` measurement steps (thermalisation first) and the state after them."""
        n_therm = min(n, self.therm_left)
        if n > n_therm:
            for key in self.e13.MEAS_KEYS:  # values fit by construction, see measurement_dtype
                new = series[key][n_therm:].astype(self.dtype)
                self.meas[key] = np.concatenate([self.meas[key], new])
        self.progress["therm_steps"] += n_therm
        self.progress["meas"] += n - n_therm
        self.progress["chunks"] += 1
        self.progress["wall_s"] += dt  # wall time of the whole batch
        self.sweeps_done += n * self.chain.every
        self.spins = spins
        self.running = sums

    def save(self) -> None:
        meta = {
            "format": self.e13.FORMAT,
            "chain": self.chain.identity(),
            "name": self.chain.name,
            "target": {"therm": self.chain.therm, "sweeps": self.chain.sweeps},
            "progress": self.progress,
            "complete": self.complete,
            "rng": {
                "bit_generator": j1j2_cuda.RNG_NAME,
                "key": list(self.key),
                "sweeps_done": self.sweeps_done,
            },
            "running": self.running,
            "backend": "cuda",
            "created": self.created,
            "updated": self.e13._now(),
            "critmc_version": critmc.__version__,
        }
        self.e13.atomic_save_npz(self.path, {"spins": self.spins, **self.meas}, meta)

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


def make_batch(states: list[GpuChainState], **batch_options) -> j1j2_cuda.GpuJ1J2Batch:
    first = states[0].chain
    return j1j2_cuda.GpuJ1J2Batch(
        first.L,
        [s.chain.g for s in states],
        [s.chain.beta for s in states],
        [s.key for s in states],
        J1=first.J1,
        start=np.stack([s.spins for s in states]),
        sweeps_done=[s.sweeps_done for s in states],
        **batch_options,
    )


def advance_batch(
    states: list[GpuChainState],
    *,
    emit,
    chunk_seconds: float = 180.0,
    chunk_sweeps: int | None = None,
    max_chunks: int | None = None,
    batch_options: dict | None = None,
) -> None:
    """Run the chains of one batch (same L, J1 and ``every``) to their targets, in chunks."""
    every = states[0].chain.every
    for s in states:
        emit(s.message("start"))
    batch, members = None, None
    rate = None  # measurement steps per second
    n_chunks = 0
    while True:
        active = [s for s in states if not s.complete]
        if not active:
            return
        if max_chunks is not None and n_chunks >= max_chunks:
            for s in active:
                emit(s.message("stopped"))
            return
        if members != active:  # first chunk, or chains have finished: a new batch
            batch, members = make_batch(active, **(batch_options or {})), active
            if n_chunks == 0:
                for s, sums in zip(active, _rows(batch.verify())):
                    if s.running is not None and s.running != sums:
                        raise RuntimeError(
                            f"{s.path}: the stored spins do not reproduce the stored sums"
                        )
        if chunk_sweeps is not None:
            n = max(1, chunk_sweeps // every)
        elif rate is None:
            n = 1
        else:
            target = chunk_seconds if n_chunks > 1 else min(chunk_seconds, SECOND_CHUNK_S)
            n = max(1, int(target * rate))
        n = min(n, min(s.steps_left for s in active))
        t0 = time.perf_counter()
        series = batch.run(n, every)
        spins = batch.state()
        dt = time.perf_counter() - t0
        if not np.array_equal(batch.sweeps_done, [s.sweeps_done + n * every for s in active]):
            raise RuntimeError("the sweep counters of the batch and of its chains differ")
        host = batch.host_sums(spins)
        for key in SUM_KEYS:  # the device measured exactly the state being checkpointed
            if not np.array_equal(series[key][:, -1], host[key]):
                raise RuntimeError(f"device and host disagree on {key} after a chunk")
        rate = n / dt if dt > 0 else rate
        n_chunks += 1
        speed = rate * every if rate else None
        for r, (s, sums) in enumerate(zip(active, _rows(host))):
            s.absorb({k: series[k][r] for k in s.e13.MEAS_KEYS}, spins[r].copy(), sums, n, dt)
            s.save()
            emit(s.message("done" if s.complete else "chunk", rate=speed, chunk_s=dt))


def _rows(sums: dict) -> list[dict]:
    """Per-chain dicts of plain ints from ``{key: (R,) array}``."""
    n = len(sums[SUM_KEYS[0]])
    return [{k: int(sums[k][r]) for k in SUM_KEYS} for r in range(n)]


def run_cuda(e13, jobs: list, monitor, batch_options: dict | None = None) -> list[str]:
    """Run ``jobs`` = ``[(chain, path, opts)]`` of ``e13.cmd_run``; returns the failed chains."""
    groups = defaultdict(list)
    for chain, path, opts in jobs:
        groups[(chain.L, chain.every, chain.J1)].append((chain, path, opts))

    def work(group) -> float:
        return sum((c.therm + c.sweeps) * c.cost_per_sweep for c, _, _ in group)

    failed = []
    for group in sorted(groups.values(), key=work, reverse=True):
        try:
            states = [GpuChainState(e13, chain, path) for chain, path, _ in group]
            advance_batch(states, emit=monitor.handle, batch_options=batch_options, **group[0][2])
        except Exception:
            error = traceback.format_exc()
            for chain, _, _ in group:
                if monitor.rows[chain.name]["state"] != "done":
                    monitor.handle({"event": "error", "chain": chain.name, "error": error})
                    failed.append(chain.name)
    return failed


if __name__ == "__main__":  # run_all.py calls every script
    print("e13_gpu: use 'e13_j1j2.py run CONFIG --backend cuda' (see --help). Nothing to do.")
