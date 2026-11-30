"""E13 - throughput of the CUDA J1-J2 backend (critmc.kernels.j1j2_cuda).

    python experiments/e13_gpu_bench.py --run [--L 64 128 256 512 1024] [--sites 6.7e7]
                                        [--replicas R] [--modes colour block] [--seconds 3]

For every lattice size, ``R = sites / L^2`` chains (at most ``--max-replicas``; or
``--replicas``) are advanced together, so that every size keeps the GPU equally busy,
and the table reports

* spin updates per nanosecond (all chains together) and milliseconds per sweep, for the
  launch modes of ``GpuJ1J2Batch``: 'colour' (4 kernel launches per sweep, all chains
  share the grid) and 'block' (one launch per call, one thread block per chain);
* the time of one measurement of all chains (reduction kernel) relative to one sweep;
* the device memory in use (driver view of the whole GPU, and the batch's own arrays).

Each timing first warms up (compilation), then repeats ``sweep`` until ``--seconds`` have
passed, ending with a device synchronisation.  A final ``verify()`` checks the device
sums against the host.  With ``--replicas`` set to the number of chains of a real
config, the table shows what that config will get (few chains of a small L are limited
by the launch overhead: compare the two modes).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from common import banner

from critmc.kernels import j1j2_cuda


def memory_used() -> float | None:
    """Device memory in use (MiB) as the driver reports it; None in the simulator."""
    try:
        from numba import cuda

        info = cuda.current_context().get_memory_info()
        return (info.total - info.free) / 2**20
    except Exception:
        return None


def time_sweeps(batch, seconds: float) -> tuple[float, int]:
    """Seconds per sweep (all chains) and the number of sweeps timed."""
    batch.sweep(2)  # compile, warm up
    batch.cuda.synchronize()
    n, total, elapsed = 2, 0, 0.0
    while True:
        t0 = time.perf_counter()
        batch.sweep(n)
        batch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total += n
        elapsed += dt
        if elapsed >= seconds:
            return elapsed / total, total
        n = int(min(max(2 * n, 0.5 * seconds / max(dt / n, 1e-9)), 1 << 20))


def time_measure(batch, seconds: float) -> float:
    """Seconds per measurement of all chains."""
    batch.sums()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 0.25 * seconds or n < 3:
        batch.sums()  # includes the copy of R x 5 numbers to the host
        n += 1
    return (time.perf_counter() - t0) / n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="e13_gpu_bench.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--run", action="store_true", help="run the benchmark (else: nothing)")
    p.add_argument("--L", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    p.add_argument("--sites", type=float, default=2.0**26, help="spins per batch (R = sites / L^2)")
    p.add_argument("--max-replicas", type=int, default=4096)
    p.add_argument("--replicas", type=int, default=None, help="fixed number of chains per size")
    p.add_argument("--modes", nargs="+", default=["colour", "block"], choices=["colour", "block"])
    p.add_argument("--seconds", type=float, default=3.0, help="timing budget per size and mode")
    p.add_argument("--g", type=float, default=0.62)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=None, help="threads per block")
    args, _ = p.parse_known_args(argv)  # run_all.py passes its own options
    if not args.run:  # run_all.py calls every script; a benchmark must be asked for
        print("e13_gpu_bench: GPU benchmark; use '--run' (see --help). Nothing to do.")
        return 0
    problem = j1j2_cuda.cuda_problem()
    if problem is not None:
        print(f"e13_gpu_bench: CUDA is not usable here (pip install 'critmc[cuda]'): {problem}")
        return 1
    from numba import cuda

    banner(f"e13_gpu_bench: J1-J2 heat bath on CUDA, g = {args.g:g}, T = {args.T:g}")
    try:
        device = cuda.get_current_device()
        print(f"device: {device.name.decode() if isinstance(device.name, bytes) else device.name}")
    except Exception:
        print("device: CUDA simulator" if j1j2_cuda.simulated() else "device: unknown")
    base = memory_used()
    head = f"{'L':>5} {'R':>5} {'mode':>7} {'upd/ns':>8} {'ms/sweep':>9} {'sweeps':>7} {'meas/sweep':>10} {'VRAM MiB':>9} {'batch MiB':>9}"
    print(head + "\n" + "-" * len(head))
    for L in args.L:
        R = args.replicas or int(max(1, min(args.max_replicas, args.sites // (L * L))))
        keys = [j1j2_cuda.chain_key(1, L, r) for r in range(R)]
        temps = args.T * (1.0 + 0.02 * (np.arange(R) % 5 - 2))  # a few temperatures around T
        for mode in args.modes:
            batch = j1j2_cuda.GpuJ1J2Batch(
                L, args.g, 1.0 / temps, keys, mode=mode, threads_per_block=args.threads
            )
            per_sweep, n = time_sweeps(batch, args.seconds)
            per_meas = time_measure(batch, args.seconds)
            batch.verify()
            used = memory_used()
            vram = "-" if used is None or not np.isfinite(used) else f"{used:.0f}"
            print(
                f"{L:>5} {R:>5} {mode:>7} {R * L * L / per_sweep * 1e-9:>8.3f} {1e3 * per_sweep:>9.4f} "
                f"{n:>7} {per_meas / per_sweep:>10.2f} {vram:>9} {batch.device_bytes / 2**20:>9.1f}"
            )
            del batch
    if base is not None and np.isfinite(base):
        print(
            f"(VRAM in use before the first batch: {base:.0f} MiB; the column is the whole device)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
