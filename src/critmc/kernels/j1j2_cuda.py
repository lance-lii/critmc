"""CUDA backend (Numba CUDA) for the frustrated J1-J2 Ising model.

    H = J1 A + J2 B,    A = sum_<ij> s_i s_j,    B = sum_<<ij>> s_i s_j,

exactly as in :mod:`critmc.kernels.j1j2` (``J1 < 0`` ferromagnetic, ``J2 = g |J1|``).
Importing this module (or ``critmc``) never needs CUDA: ``numba.cuda`` is imported
and the kernels are compiled on first use.  :func:`cuda_available` tells whether a
device (or the simulator, ``NUMBA_ENABLE_CUDASIM=1``) is there.

Update: four-colour checkerboard heat bath
    Site ``i = x + L y`` has colour ``c = (x % 2) + 2 (y % 2)``.  The eight J1 and
    J2 neighbours of a site differ from it in the parity of x or of y, so (for
    even ``L >= 4``) no two sites of a colour interact and a whole colour is
    updated in parallel from fixed neighbours.  One sweep updates the colours
    0, 1, 2, 3 in this order.  Each update draws ``s_i = +1`` with the heat-bath
    probability ``P(+1) = 1 / (1 + exp(2 beta (J1 h1 + J2 h2)))`` of
    :func:`critmc.kernels.j1j2.heatbath_table` (``h1``, ``h2``: plain sums over the
    four nearest and the four diagonal neighbours).  This is a valid Markov chain
    for the Boltzmann weight, but not the typewriter chain of the CPU kernel:
    cpu and cuda runs agree statistically, not bit by bit.

Random numbers: Philox4x32-10 (Salmon et al., SC'11; Random123), counter based
    ``key = (k0, k1)`` is the 64-bit seed of the chain, ``counter = (site index,
    sweep low word, sweep high word, colour)``.  A site is updated once per sweep,
    so every (chain, site, sweep) owns one 128-bit block; its first two words
    form a 64-bit uniform integer ``u``.  The state of a chain is therefore just
    ``(spins, sweeps done)``: runs are bit-reproducible, independent of how the
    chains are batched and chunked, and resumable.  Counter word 3 = 0xFFFFFFFF
    is reserved for the random initial state.

Acceptance without floating point
    The 25 probabilities per chain are turned on the host, in float64, into
    integer thresholds ``t = floor(P(+1) 2^64)`` (uint64, computed from whichever
    of ``P`` and ``1 - P`` is below 1/2, so both tails are accurate), and the
    kernel sets ``s_i = +1`` iff ``u < t``.  The realised probability is
    ``t / 2^64``: it differs from the float64 value by less than 2^-64 (absolute)
    plus the float64 rounding of ``P`` itself, and ``P = 1`` is realised as
    ``1 - 2^-64``.  No float32 and no device ``exp`` is involved.

Layout and memory
    ``R`` chains of the same ``L`` (each with its own ``beta``, ``g``, key and
    sweep counter) live in one device array ``spins[r, y, x]`` (int8), whose
    ``(R, L * L)`` view is the CPU code's flat layout ``i = x + L y``.  VRAM:
    ``R L^2`` bytes for the spins (64 chains of L = 1024: 64 MiB), 200 bytes of
    thresholds per chain and a measurement buffer of at most ``BUFFER_BYTES``
    (16 MiB): far below 1 GiB for any sensible batch.

Measurements: ``A, B, M, Mx, My`` are recomputed from the spins on the device,
    exactly (int32; one thread per lattice row, combined with atomic adds), with
    the stripe signs of :class:`critmc.models.J1J2`, ``px = (-1)^x``, ``py = (-1)^y``.
"""

from __future__ import annotations

import functools
import math

import numpy as np

RNG_NAME = "philox4x32-10"
ALGORITHM = "checkerboard4-heatbath"
INIT_WORD = 0xFFFFFFFF  # counter word 3 of the random initial state (updates use 0..3)
BUFFER_BYTES = 16 << 20  # device measurement buffer
SYNC_EVERY = 2048  # kernel launches between explicit synchronisations
KEYS = ("A", "B", "M", "Mx", "My")
MAX_L = 16384  # A, B (|.| <= 2 N) must fit into int32

# Philox4x32 constants (Random123 philox.h), as uint64 so that all kernel arithmetic
# is unsigned 64-bit with explicit masks (uint32 x uint32 products never overflow).
_M0 = np.uint64(0xD2511F53)
_M1 = np.uint64(0xCD9E8D57)
_W0 = np.uint64(0x9E3779B9)
_W1 = np.uint64(0xBB67AE85)
_MASK = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)


# ---------------------------------------------------------------------------
# host side: reference Philox, keys, thresholds, reference sweep (no CUDA needed)
# ---------------------------------------------------------------------------
def philox4x32(counter, key, rounds: int = 10) -> np.ndarray:
    """Reference Philox4x32-``rounds``: ``counter`` = 4 words, ``key`` = 2 words (uint32).

    The words may be arrays (broadcast against each other); returns the four output
    words stacked on the last axis, dtype uint32.  Pure NumPy.
    """
    c0, c1, c2, c3 = (np.asarray(c, dtype=np.uint64) & _MASK for c in counter)
    k0, k1 = (np.asarray(k, dtype=np.uint64) & _MASK for k in key)
    for r in range(rounds):
        if r:
            k0 = (k0 + _W0) & _MASK
            k1 = (k1 + _W1) & _MASK
        p0 = _M0 * c0
        p1 = _M1 * c2
        c0, c1, c2, c3 = (p1 >> _S32) ^ c1 ^ k0, p1 & _MASK, (p0 >> _S32) ^ c3 ^ k1, p0 & _MASK
    return np.stack(np.broadcast_arrays(c0, c1, c2, c3), axis=-1).astype(np.uint32)


def philox_u64(site, sweep, word3, key) -> np.ndarray:
    """The 64-bit uniform integer of ``(site, sweep, word3)`` for ``key`` that the kernels draw."""
    sweep = np.asarray(sweep, dtype=np.uint64)
    out = philox4x32((site, sweep & _MASK, sweep >> _S32, word3), key).astype(np.uint64)
    return (out[..., 0] << _S32) | out[..., 1]


def chain_key(seed: int | None, *keys) -> tuple[int, int]:
    """Key ``(k0, k1)`` of the stream ``(seed, *keys)`` (:func:`critmc.rng.seed_sequence`)."""
    from ..rng import seed_sequence

    k0, k1 = seed_sequence(seed, *keys).generate_state(2, np.uint32)
    return int(k0), int(k1)


def _as_key(seed) -> tuple[int, int]:
    if isinstance(seed, (tuple, list, np.ndarray)):
        k0, k1 = (int(k) for k in seed)
        if not (0 <= k0 < 1 << 32 and 0 <= k1 < 1 << 32):
            raise ValueError(f"key words must be 32-bit, got {seed!r}")
        return k0, k1
    seed = int(seed)
    if not 0 <= seed < 1 << 64:
        raise ValueError(f"an integer seed must be a 64-bit unsigned number, got {seed}")
    return seed & 0xFFFFFFFF, seed >> 32


def threshold_table(beta: float, j1: float, j2: float) -> np.ndarray:
    """``t[(h1 + 4) / 2, (h2 + 4) / 2] = floor(P(s = +1) 2^64)`` as uint64, shape ``(5, 5)``.

    ``P(+1) = 1 / (1 + exp(x))`` with ``x = 2 beta (J1 h1 + J2 h2)``, the heat-bath
    probability of :func:`critmc.kernels.j1j2.heatbath_table`; the smaller of ``P``
    and ``1 - P`` is evaluated, so neither tail loses precision.
    """
    table = np.empty((5, 5), dtype=np.uint64)
    for i1, h1 in enumerate(range(-4, 5, 2)):
        for i2, h2 in enumerate(range(-4, 5, 2)):
            x = 2.0 * beta * (j1 * h1 + j2 * h2)
            small = math.exp(-abs(x))
            tail = int(small / (1.0 + small) * 2.0**64)  # floor(min(P, 1 - P) 2^64), <= 2^63
            t = tail if x >= 0.0 else (1 << 64) - tail
            table[i1, i2] = min(t, (1 << 64) - 1)
    return table


def colour_of(L: int) -> np.ndarray:
    """Colour ``(x % 2) + 2 (y % 2)`` of every site ``i = x + L y``."""
    i = np.arange(L * L)
    return (i % L) % 2 + 2 * ((i // L) % 2)


def random_spins(L: int, key) -> np.ndarray:
    """The 'random' start of the chain with Philox ``key``: flat int8 spins."""
    words = philox4x32((np.arange(L * L), 0, 0, INIT_WORD), key)
    return (2 * (words[:, 0] & np.uint32(1)).astype(np.int8) - 1).astype(np.int8)


def reference_sweeps(spins, L, thresholds, keys, sweeps_done, n: int = 1) -> np.ndarray:
    """``n`` sweeps of every chain in pure NumPy: the specification of the CUDA kernels.

    ``spins``: ``(R, L * L)`` int8 in the CPU layout (not modified); ``thresholds``:
    ``(R, 5, 5)`` from :func:`threshold_table`; ``keys``: ``(R, 2)``; ``sweeps_done``:
    ``(R,)`` sweep counters.  Uses the neighbour tables of :func:`critmc.lattice.square_nnn`,
    not the coordinate arithmetic of the kernels.
    """
    from ..lattice import square_nnn

    lattice, nbr2, _ = square_nnn(L)
    colour = colour_of(L)
    s = np.array(spins, dtype=np.int8).reshape(len(keys), L * L)
    keys = np.asarray(keys, dtype=np.uint64)
    for r in range(len(keys)):
        for k in range(n):
            sweep = int(sweeps_done[r]) + k
            for c in range(4):
                sites = np.flatnonzero(colour == c)
                h1 = s[r][lattice.nbr[sites]].sum(axis=1, dtype=np.int64)
                h2 = s[r][nbr2[sites]].sum(axis=1, dtype=np.int64)
                u = philox_u64(sites, sweep, c, (keys[r, 0], keys[r, 1]))
                up = u < thresholds[r][(h1 + 4) // 2, (h2 + 4) // 2]
                s[r, sites] = np.where(up, 1, -1)
    return s


# ---------------------------------------------------------------------------
# device side
# ---------------------------------------------------------------------------
def cuda_available() -> bool:
    """True if Numba CUDA can run kernels here (a CUDA device, or the simulator)."""
    return cuda_problem() is None


def cuda_problem() -> str | None:
    """Why Numba CUDA cannot be used here (one line), or None if it can."""
    try:
        from numba import cuda
    except Exception as exc:  # numba-cuda missing or incompatible with numba / numpy
        return f"numba.cuda cannot be imported ({type(exc).__name__}: {exc})"
    try:
        if cuda.is_available():
            return None
    except Exception as exc:  # broken driver or toolkit
        return f"numba.cuda.is_available() failed ({type(exc).__name__}: {exc})"
    return "numba.cuda finds no CUDA device (driver or GPU missing)"


def _device_functions(jit):
    """The kernel bodies, compiled with ``jit``.

    ``jit`` is ``cuda.jit(device=True)`` for the device, or ``numba.njit`` to run the
    very same code (same typing rules, machine integers) on the host, as the tests do.
    """

    @jit
    def philox64(site, sweep, word3, k0, k1):
        # Philox4x32-10 of counter (site, sweep lo, sweep hi, word3); returns words 0, 1
        c0 = np.uint64(site) & _MASK
        c1 = sweep & _MASK
        c2 = sweep >> _S32
        c3 = np.uint64(word3) & _MASK
        for r in range(10):
            if r > 0:
                k0 = (k0 + _W0) & _MASK
                k1 = (k1 + _W1) & _MASK
            p0 = _M0 * c0
            p1 = _M1 * c2
            n0 = (p1 >> _S32) ^ c1 ^ k0
            n2 = (p0 >> _S32) ^ c3 ^ k1
            c1 = p1 & _MASK
            c3 = p0 & _MASK
            c0 = n0
            c2 = n2
        return (c0 << _S32) | c1

    @jit
    def update_site(spins, thr, keys, r, k, colour, sweep):
        # heat-bath update of the k-th site of `colour` in chain r (sweep: uint64)
        # (indices are divided as uint32: 64-bit integer division is slow on GPUs)
        size = spins.shape[1]
        half = size >> 1
        j = np.int64(np.uint32(k) // np.uint32(half))
        x = 2 * (k - j * half) + (colour & 1)
        y = 2 * j + (colour >> 1)
        xp = x + 1 if x + 1 < size else 0
        xm = x - 1 if x > 0 else size - 1
        yp = y + 1 if y + 1 < size else 0
        ym = y - 1 if y > 0 else size - 1
        h1 = (
            np.int32(spins[r, y, xp])
            + np.int32(spins[r, y, xm])
            + np.int32(spins[r, yp, x])
            + np.int32(spins[r, ym, x])
        )
        h2 = (
            np.int32(spins[r, yp, xp])
            + np.int32(spins[r, ym, xm])
            + np.int32(spins[r, ym, xp])
            + np.int32(spins[r, yp, xm])
        )
        u = philox64(y * size + x, sweep, colour, np.uint64(keys[r, 0]), np.uint64(keys[r, 1]))
        if u < thr[r, (h1 + 4) >> 1, (h2 + 4) >> 1]:
            spins[r, y, x] = 1
        else:
            spins[r, y, x] = -1

    @jit
    def row_sums(spins, r, y):
        # contributions of row y of chain r to (A, B, M, Mx, My)
        size = spins.shape[1]
        yp = y + 1 if y + 1 < size else 0
        ym = y - 1 if y > 0 else size - 1
        a = np.int32(0)
        b = np.int32(0)
        m = np.int32(0)
        mx = np.int32(0)
        for x in range(size):
            xp = x + 1 if x + 1 < size else 0
            s = np.int32(spins[r, y, x])
            # bonds to +x and +y (A); to +(1, 1) and +(1, -1) (B), as in square_nnn
            a += s * (np.int32(spins[r, y, xp]) + np.int32(spins[r, yp, x]))
            b += s * (np.int32(spins[r, yp, xp]) + np.int32(spins[r, ym, xp]))
            m += s
            if x & 1:  # px = (-1)^x
                mx -= s
            else:
                mx += s
        my = -m if y & 1 else m  # py = (-1)^y
        return a, b, m, mx, my

    return philox64, update_site, row_sums


_EMULATOR = None


def emulate(spins, L, thresholds, keys, sweeps_done, n_meas: int, every: int = 1):
    """Run the kernel code on the host: what :meth:`GpuJ1J2Batch.run` must return, bit for bit.

    The device functions of the kernels (:func:`_device_functions`) are compiled with
    ``numba.njit`` and applied chain by chain, colour by colour.  Arguments as for
    :func:`reference_sweeps`; returns ``(spins, series)`` with the final spins
    ``(R, L * L)`` and ``series[key]`` of shape ``(R, n_meas)`` (int32).  No CUDA needed.
    """
    global _EMULATOR
    if _EMULATOR is None:
        from numba import njit

        _, update_site, row_sums = _device_functions(njit)

        @njit
        def run(spins, thr, keys, offsets, n_meas, every, out):
            n_chains, size = spins.shape[0], spins.shape[1]
            per = (size >> 1) * (size >> 1)
            for r in range(n_chains):
                sweep = offsets[r]
                for meas in range(n_meas):
                    for _ in range(every):
                        for colour in range(4):
                            for k in range(per):
                                update_site(spins, thr, keys, r, k, colour, sweep)
                        sweep += np.uint64(1)
                    for y in range(size):
                        sums = row_sums(spins, r, y)
                        for q in range(5):
                            out[q, r, meas] += sums[q]

        _EMULATOR = run
    keys = np.ascontiguousarray(keys, dtype=np.uint32).reshape(-1, 2)
    n_chains = len(keys)
    s = np.array(spins, dtype=np.int8).reshape(n_chains, L, L)
    out = np.zeros((5, n_chains, int(n_meas)), dtype=np.int32)
    offsets = np.broadcast_to(np.asarray(sweeps_done, dtype=np.uint64), (n_chains,)).copy()
    thr = np.ascontiguousarray(thresholds, dtype=np.uint64)
    _EMULATOR(s, thr, keys, offsets, int(n_meas), int(every), out)
    return s.reshape(n_chains, L * L), {key: out[q] for q, key in enumerate(KEYS)}


def simulated() -> bool:
    """True if Numba CUDA runs as its CPU simulator (``NUMBA_ENABLE_CUDASIM=1``)."""
    from numba import config

    return bool(getattr(config, "ENABLE_CUDASIM", False))


_KERNELS = None
cuda = None  # numba.cuda once the kernels exist (a module global: the simulator swaps it)


def _kernels():
    """Define (once) and return ``(cuda, update_colour, sweep_blocks, measure)``."""
    global _KERNELS, cuda
    if _KERNELS is not None:
        return _KERNELS
    from numba import cuda

    _, update_site, row_sums = _device_functions(cuda.jit(device=True))

    @cuda.jit
    def update_colour(spins, thr, keys, offsets, step, colour):
        # one colour of sweep `offsets[r] + step` in every chain (grid-stride loop)
        half = spins.shape[1] >> 1
        per = half * half
        total = spins.shape[0] * per
        start = cuda.grid(1)
        stride = cuda.gridsize(1)
        for idx in range(start, total, stride):
            r = np.int64(np.uint32(idx) // np.uint32(per))
            update_site(spins, thr, keys, r, idx - r * per, colour, offsets[r] + np.uint64(step))

    @cuda.jit
    def sweep_blocks(spins, thr, keys, offsets, step, n_sweeps):
        # `n_sweeps` whole sweeps in one launch: block b owns chain b, and the barrier
        # between colours (and sweeps) is the block-wide syncthreads()
        r = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        n_threads = cuda.blockDim.x
        half = spins.shape[1] >> 1
        per = half * half
        if r < spins.shape[0]:
            for n in range(n_sweeps):
                sweep = offsets[r] + np.uint64(step) + np.uint64(n)
                for colour in range(4):
                    for k in range(tid, per, n_threads):
                        update_site(spins, thr, keys, r, k, colour, sweep)
                    cuda.syncthreads()

    @cuda.jit
    def measure(spins, out, slot):
        # out[slot, r] += (A, B, M, Mx, My) of chain r; one row of a chain per iteration
        size = spins.shape[1]
        total = spins.shape[0] * size
        start = cuda.grid(1)
        stride = cuda.gridsize(1)
        for idx in range(start, total, stride):
            r = np.int64(np.uint32(idx) // np.uint32(size))
            a, b, m, mx, my = row_sums(spins, r, idx - r * size)
            cuda.atomic.add(out, (slot, r, 0), a)
            cuda.atomic.add(out, (slot, r, 1), b)
            cuda.atomic.add(out, (slot, r, 2), m)
            cuda.atomic.add(out, (slot, r, 3), mx)
            cuda.atomic.add(out, (slot, r, 4), my)

    _KERNELS = (cuda, update_colour, sweep_blocks, measure)
    return _KERNELS


@functools.lru_cache(maxsize=2)
def _host_model(L: int, j1: float):
    from ..models import J1J2

    return J1J2(L, 0.0, J1=j1)  # g does not enter the tables


class GpuJ1J2Batch:
    """``R`` independent J1-J2 chains of one lattice size on a CUDA device.

    Parameters
    ----------
    L:
        Lattice size (even, ``4 <= L <= 16384``).
    g_list, beta_list:
        ``J2 / |J1|`` and inverse temperature per chain (scalars are broadcast).
    seeds:
        Per chain a 64-bit integer or a pair of 32-bit words ``(k0, k1)``, the Philox
        key (see :func:`chain_key`).  Chains with equal keys draw equal numbers.
    start:
        A start name of :class:`critmc.models.J1J2` ('random', 'ordered', 'stripe', ...)
        or spins of shape ``(R, L * L)`` / ``(L * L,)`` in the CPU layout.  'random'
        is drawn from the chain's own Philox stream (:func:`random_spins`).
    sweeps_done:
        Sweep counter(s) the chains continue from (with ``start`` = saved spins).
    mode:
        'colour': one kernel launch per colour, all chains share the grid (default).
        'block': one launch per :meth:`sweep` call, one thread block per chain with
        ``syncthreads`` between colours; fewer launches, but at most 1024 threads per
        chain.  Both give bit-identical chains.
    threads_per_block, max_blocks:
        Launch geometry (defaults 256, unlimited; 'block' mode: up to 1024 threads;
        in the simulator 4 threads and 2 blocks).  It never changes the results.
    """

    def __init__(
        self,
        L: int,
        g_list,
        beta_list,
        seeds,
        J1: float = -1.0,
        start="random",
        *,
        sweeps_done=0,
        mode: str = "colour",
        threads_per_block: int | None = None,
        max_blocks: int | None = None,
    ):
        L = int(L)
        if L < 4 or L % 2 or L > MAX_L:
            raise ValueError(f"the CUDA J1-J2 backend needs an even L in [4, {MAX_L}], got {L}")
        if mode not in ("colour", "block"):
            raise ValueError(f"mode must be 'colour' or 'block', got {mode!r}")
        self.keys = np.array([_as_key(s) for s in np.atleast_1d(np.asarray(seeds, dtype=object))])
        self.keys = self.keys.astype(np.uint32).reshape(-1, 2)
        self.R = R = len(self.keys)
        if R * L * L >= 1 << 31:
            raise ValueError(f"{R} chains of L = {L} exceed the 2^31 sites of one batch")
        self.L = L
        self.n_sites = L * L
        self.J1 = float(J1)
        self.g = np.broadcast_to(np.asarray(g_list, dtype=np.float64), (R,)).copy()
        self.beta = np.broadcast_to(np.asarray(beta_list, dtype=np.float64), (R,)).copy()
        ok = np.isfinite(self.g).all() and np.isfinite(self.beta).all() and math.isfinite(self.J1)
        if not ok or self.J1 == 0.0:
            raise ValueError("need finite g and beta and a finite, nonzero J1")
        self.J2 = self.g * abs(self.J1)
        self.thresholds = np.stack(
            [threshold_table(b, self.J1, j2) for b, j2 in zip(self.beta, self.J2)]
        )
        self.mode = mode
        self._model = None
        self._launches = 0

        self.cuda, self._update, self._sweep_blocks, self._measure = _kernels()
        per = self.n_sites // 4
        if simulated():  # every simulated thread is a Python thread: keep them few
            self.tpb = int(threads_per_block or 4)
            max_blocks = 2 if max_blocks is None else max_blocks
        elif mode == "block":
            self.tpb = int(threads_per_block or min(1024, per))
        else:
            self.tpb = int(threads_per_block or 256)
        self.max_blocks = max_blocks
        self._thr = self.cuda.to_device(self.thresholds)
        self._keys = self.cuda.to_device(self.keys)
        if isinstance(start, str):
            if start == "random":
                spins = np.stack([random_spins(L, k) for k in self.keys])
            else:
                spins = self.model.initial_state(start, None)
        else:
            spins = start
        self.set_state(spins, sweeps_done)

    # -- host helpers -------------------------------------------------------------------
    @property
    def model(self):
        """A CPU :class:`critmc.models.J1J2` of this size (neighbour and sign tables)."""
        if self._model is None:
            self._model = _host_model(self.L, self.J1)
        return self._model

    def _blocks(self, work: int) -> int:
        blocks = max(1, -(-work // self.tpb))
        return blocks if self.max_blocks is None else min(blocks, int(self.max_blocks))

    @property
    def sweeps_done(self) -> np.ndarray:
        """Sweeps performed by each chain, shape ``(R,)`` (int64)."""
        return (self._base + self._step).astype(np.int64)

    @property
    def device_bytes(self) -> int:
        """Bytes this batch holds on the device (without the transient measurement buffer)."""
        return self.R * self.n_sites + self.thresholds.nbytes + self.keys.nbytes + 8 * self.R

    def state(self) -> np.ndarray:
        """Spins of all chains in the CPU layout, shape ``(R, L * L)`` int8 (a host copy)."""
        return self._spins.copy_to_host().reshape(self.R, self.n_sites)

    def set_state(self, spins, sweeps_done=None) -> None:
        """Load spins (``(R, N)`` or ``(N,)``, values +-1) and, if given, the sweep counters."""
        s = np.asarray(spins)
        if s.shape not in ((self.n_sites,), (self.R, self.n_sites)) or not np.all(np.abs(s) == 1):
            raise ValueError(f"spins must be +-1 with shape ({self.R}, {self.n_sites})")
        s = np.broadcast_to(s.astype(np.int8), (self.R, self.n_sites))
        self._spins = self.cuda.to_device(np.ascontiguousarray(s).reshape(self.R, self.L, self.L))
        if sweeps_done is None:  # keep counting (0 for a new batch)
            done = self.sweeps_done if hasattr(self, "_base") else np.zeros(self.R, np.int64)
        else:
            done = np.broadcast_to(np.asarray(sweeps_done, dtype=np.int64), (self.R,))
            if np.any(done < 0):
                raise ValueError("sweeps_done must be non-negative")
        self._base = done.astype(np.uint64)
        self._step = 0
        self._offsets = self.cuda.to_device(self._base)

    # -- updates ------------------------------------------------------------------------
    def _count(self, launches: int) -> None:
        self._launches += launches
        if self._launches >= SYNC_EVERY:  # bound the queue of pending launches
            self.cuda.synchronize()
            self._launches = 0

    def sweep(self, n: int = 1) -> None:
        """``n`` sweeps (colours 0, 1, 2, 3 each) of every chain."""
        n = int(n)
        if n <= 0:
            return
        if self.mode == "block":
            self._sweep_blocks[(self.R,), (self.tpb,)](
                self._spins, self._thr, self._keys, self._offsets, self._step, n
            )
            self._step += n
            self._count(1)
            return
        launch = self._update[(self._blocks(self.R * self.n_sites // 4),), (self.tpb,)]
        for _ in range(n):
            for colour in range(4):
                launch(self._spins, self._thr, self._keys, self._offsets, self._step, colour)
            self._step += 1
            self._count(4)

    # -- measurements -------------------------------------------------------------------
    def _measure_into(self, buf, slot: int) -> None:
        self._measure[(self._blocks(self.R * self.L),), (self.tpb,)](self._spins, buf, slot)
        self._count(1)

    def sums(self) -> dict[str, np.ndarray]:
        """``A, B, M, Mx, My`` of the current spins, computed on the device; ``(R,)`` int64 each."""
        buf = self.cuda.to_device(np.zeros((1, self.R, 5), dtype=np.int32))
        self._measure_into(buf, 0)
        host = buf.copy_to_host()[0].astype(np.int64)
        return {key: host[:, q].copy() for q, key in enumerate(KEYS)}

    def host_sums(self, spins=None) -> dict[str, np.ndarray]:
        """The same sums from the host: the CPU kernels ``bond_sum`` and ``magnetizations``."""
        from . import j1j2 as k_j1j2

        model = self.model
        spins = self.state() if spins is None else spins
        out = {key: np.empty(self.R, dtype=np.int64) for key in KEYS}
        for r in range(self.R):
            s = np.ascontiguousarray(spins[r])
            out["A"][r] = k_j1j2.bond_sum(s, model.lattice.bonds)
            out["B"][r] = k_j1j2.bond_sum(s, model.bonds2)
            out["M"][r], out["Mx"][r], out["My"][r] = k_j1j2.magnetizations(s, model.px, model.py)
        return out

    def verify(self) -> dict[str, np.ndarray]:
        """Check the device sums against the host recomputation; returns them."""
        device, host = self.sums(), self.host_sums()
        for key in KEYS:
            if not np.array_equal(device[key], host[key]):
                raise RuntimeError(
                    f"device and host disagree on {key}: {device[key]} != {host[key]}"
                )
        return device

    def run(self, n_meas: int, every: int = 1) -> dict[str, np.ndarray]:
        """``n_meas`` times: ``every`` sweeps, then a measurement on the device.

        Returns ``A, B, M, Mx, My`` as int32 arrays of shape ``(R, n_meas)``.  The
        measurements stay on the device and are copied in chunks of at most
        ``BUFFER_BYTES``.
        """
        n_meas, every = int(n_meas), int(every)
        if n_meas < 0 or every < 1:
            raise ValueError("need n_meas >= 0 and every >= 1")
        out = np.empty((5, self.R, n_meas), dtype=np.int32)
        cap = max(1, BUFFER_BYTES // (20 * self.R))
        done = 0
        while done < n_meas:
            k = min(cap, n_meas - done)
            buf = self.cuda.to_device(np.zeros((k, self.R, 5), dtype=np.int32))
            for slot in range(k):
                self.sweep(every)
                self._measure_into(buf, slot)
            out[:, :, done : done + k] = buf.copy_to_host().transpose(2, 1, 0)
            done += k
        return {key: out[q] for q, key in enumerate(KEYS)}
