"""The CUDA backend of the J1-J2 model (critmc.kernels.j1j2_cuda, experiments/e13_gpu.py).

Three layers, so that as much as possible is checked without a GPU:

* always: the Philox reference against the Random123 known-answer vectors, the
  four-colouring, the integer thresholds, and the *kernel code itself* compiled with
  ``numba.njit`` (``j1j2_cuda.emulate``) against a pure-NumPy reference and against the
  exact enumeration of the 4 x 4 torus;
* with numba-cuda installed: the real kernels in the CUDA simulator, in a subprocess
  (``NUMBA_ENABLE_CUDASIM`` must be set before ``numba.cuda`` is imported);
* with a CUDA device (``-m gpu``): the kernels on the GPU against the emulator (bit for
  bit), the host sums and the exact enumeration.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_j1j2 import all_4x4, exact_4x4  # noqa: F401  (all_4x4 is a fixture)

from critmc import J1J2, square_nnn
from critmc.kernels import j1j2 as k_j1j2
from critmc.kernels import j1j2_cuda as jc

ROOT = Path(__file__).resolve().parents[1]
CASES = [(g, beta) for g in (0.0, 0.56, 0.62) for beta in (0.3, 0.8)]


# -- Philox4x32-10 -----------------------------------------------------------------------
# Random123 examples/kat_vectors, lines "philox4x32 10 <counter> <key> <expected>"
KAT = [
    ((0, 0, 0, 0), (0, 0), "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
    ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, "408f276d 41c83b0e a20bc7c6 6d5451fd"),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        "d16cfe09 94fdcceb 5001e420 24126ea1",
    ),
]


@pytest.mark.parametrize("counter, key, expected", KAT)
def test_philox_known_answers(counter, key, expected):
    out = jc.philox4x32(counter, key)
    assert out.dtype == np.uint32 and out.shape == (4,)
    assert " ".join(f"{int(w):08x}" for w in out) == expected


def test_philox_vectorised_and_u64():
    counters = np.array([k[0] for k in KAT]).T
    keys = np.array([k[1] for k in KAT]).T
    out = jc.philox4x32(counters, keys)
    for row, (_, _, expected) in zip(out, KAT):
        assert " ".join(f"{int(w):08x}" for w in row) == expected
    # the kernels' draw: words 0 and 1 of counter (site, sweep lo, sweep hi, colour)
    sweep = (0x13198A2E << 32) | 0x85A308D3
    u = jc.philox_u64(0x243F6A88, sweep, 0x03707344, (0xA4093822, 0x299F31D0))
    assert int(u) == 0xD16CFE0994FDCCEB
    # every (site, sweep, colour, key) owns its own block
    sites = np.arange(64)
    draws = {
        tuple(jc.philox_u64(sites, sw, c, key).tolist())
        for sw in (0, 1, 1 << 32)
        for c in range(4)
        for key in ((1, 2), (2, 1))
    }
    assert len(draws) == 24 and len({u for d in draws for u in d}) == 24 * 64


def test_chain_keys_and_random_start():
    assert jc.chain_key(7, 0, 4, 1) == jc.chain_key(7, 0, 4, 1)
    keys = {jc.chain_key(7, g, L, t) for g in range(3) for L in (4, 6) for t in range(3)}
    assert len(keys) == 18 and all(0 <= w < 1 << 32 for k in keys for w in k)
    s = jc.random_spins(32, (1, 2))
    assert s.dtype == np.int8 and set(s.tolist()) == {-1, 1} and abs(int(s.sum())) < 150
    assert not np.array_equal(s, jc.random_spins(32, (1, 3)))


# -- geometry ------------------------------------------------------------------------------
@pytest.mark.parametrize("L", [4, 6, 8])
def test_no_two_sites_of_a_colour_share_a_bond(L):
    lattice, nbr2, bonds2 = square_nnn(L)
    colour = jc.colour_of(L)
    x, y = lattice.coords[:, 0], lattice.coords[:, 1]
    np.testing.assert_array_equal(colour, x % 2 + 2 * (y % 2))
    assert np.bincount(colour).tolist() == [L * L // 4] * 4
    for bonds in (lattice.bonds, bonds2):  # J1 and J2 bonds
        assert np.all(colour[bonds[:, 0]] != colour[bonds[:, 1]])
    for table in (lattice.nbr, nbr2):  # and every neighbour entry of the update
        assert np.all(colour[table] != colour[:, None])


# -- thresholds ----------------------------------------------------------------------------
@pytest.mark.parametrize("beta, j1, j2", [(0.4, -1.0, 0.0), (1.0, -1.0, 0.62), (0.7, 1.5, 0.9)])
def test_thresholds_are_the_cpu_heatbath_probabilities(beta, j1, j2):
    p_up = k_j1j2.heatbath_table(beta, j1, j2)[::2, ::2]  # local sums are even
    t = jc.threshold_table(beta, j1, j2)
    assert t.dtype == np.uint64 and t.shape == (5, 5)
    # floor(P 2^64): within 2^-64 of the float64 probability (and its rounding)
    np.testing.assert_allclose(t.astype(np.float64) / 2.0**64, p_up, rtol=1e-15, atol=2.0**-63)
    # P(+1 | h) + P(+1 | -h) = 1, to one unit of 2^-64
    total = np.array([[int(t[i, j]) + int(t[4 - i, 4 - j]) for j in range(5)] for i in range(5)])
    assert np.all(np.abs(total - (1 << 64)) <= 1)
    assert int(t[2, 2]) == 1 << 63  # zero field


def test_thresholds_at_low_temperature():
    t = jc.threshold_table(200.0, -1.0, 0.62)  # P is 0 or 1 to 2^-64, or exactly 1/2
    assert set(t.ravel().tolist()) <= {0, 1 << 63, (1 << 64) - 1}
    assert int(t[4, 0]) == (1 << 64) - 1 and int(t[0, 4]) == 0  # h1 = 4, h2 = -4: up
    tiny = jc.threshold_table(1.0, -1.0, 0.0)
    # both tails keep their relative precision: 1 - P(+1 | h1 = 4) is not rounded away
    assert abs(int(tiny[0, 2]) - int(2.0**64 / (1.0 + np.exp(8.0)))) <= 4
    assert (1 << 64) - int(tiny[4, 2]) == int(tiny[0, 2])


# -- the kernel code on the host -------------------------------------------------------------
def batch_inputs(L, cases, seed=11):
    keys = np.array([jc.chain_key(seed, i) for i in range(len(cases))], dtype=np.uint32)
    thr = np.stack([jc.threshold_table(beta, -1.0, g) for g, beta in cases])
    spins = np.stack([jc.random_spins(L, k) for k in keys])
    return spins, thr, keys


@pytest.mark.parametrize("L", [4, 6, 16])
def test_kernel_code_equals_the_numpy_reference(L):
    """Same spins from the kernels' coordinate arithmetic and from the neighbour tables."""
    spins, thr, keys = batch_inputs(L, CASES[:3])
    done = np.array([0, (1 << 32) - 2, 12345678901], dtype=np.uint64)  # crosses 2^32
    ref = jc.reference_sweeps(spins, L, thr, keys, done, 4)
    out, series = jc.emulate(spins, L, thr, keys, done, n_meas=2, every=2)
    np.testing.assert_array_equal(out, ref)
    assert not np.array_equal(out, spins)
    # the measurement rows against the CPU kernels, stripe signs included
    model = J1J2(L, 0.5)
    for r, s in enumerate(ref):
        a, b = model.bond_sums(s)
        m, mx, my = k_j1j2.magnetizations(s, model.px, model.py)
        got = [int(series[k][r, -1]) for k in jc.KEYS]
        assert got == [a, b, m, mx, my]
    # chunking does not matter: 1 + 3 sweeps continue the same chain
    mid, _ = jc.emulate(spins, L, thr, keys, done, 1, 1)
    end, _ = jc.emulate(mid, L, thr, keys, done + np.uint64(1), 1, 3)
    np.testing.assert_array_equal(end, ref)


def test_stripe_signs_match_the_cpu_convention():
    """Mx belongs to (-1)^x with i = x + L y: a state striped along x has Mx = N, My = 0."""
    L = 6
    model = J1J2(L, 0.6)
    px, py = model.px.astype(np.int8), model.py.astype(np.int8)
    assert model.px[1] == -1 and model.py[1] == 1 and model.py[L] == -1  # i = x + L y
    thr = np.stack([jc.threshold_table(0.5, -1.0, 0.6)] * 2)
    keys = np.array([(1, 2), (3, 4)], dtype=np.uint32)
    _, series = jc.emulate(np.stack([px, py]), L, thr, keys, 0, n_meas=1, every=0)
    assert series["Mx"][:, 0].tolist() == [L * L, 0] and series["My"][:, 0].tolist() == [0, L * L]
    assert series["A"][:, 0].tolist() == [0, 0] and series["B"][:, 0].tolist() == [-2 * L * L] * 2


def replica_statistics(series, g, n_sites=16):
    """Per-chain time averages of e, e^2, m2, m4: shape (4, R)."""
    e = (-series["A"] + g * series["B"]) / n_sites
    m2 = (series["Mx"].astype(np.float64) ** 2 + series["My"].astype(np.float64) ** 2) / n_sites**2
    return np.array([x.mean(axis=1) for x in (e, e * e, m2, m2 * m2)])


def assert_exact(stats, exact, z_max=4.0):
    """Means over independent chains against exact values (errors from the chain spread)."""
    n = stats.shape[1]
    for values, key in zip(stats, ("e", "e2", "m2", "m4")):
        mean, err = values.mean(), values.std(ddof=1) / np.sqrt(n)
        z = (mean - exact[key]) / err
        text = f"{key}: {mean:.6f} +- {err:.2e} vs exact {exact[key]:.6f} (z = {z:.2f})"
        assert abs(z) < z_max, text


N_REPLICAS, N_THERM, N_MEAS = 64, 500, 4000


@pytest.mark.parametrize("g, beta", CASES)
def test_kernel_code_matches_enumeration_4x4(all_4x4, g, beta):  # noqa: F811
    """The checkerboard heat bath as the kernels code it samples the Boltzmann weight."""
    spins, thr, keys = batch_inputs(4, [(g, beta)] * N_REPLICAS, seed=5)
    spins, _ = jc.emulate(spins, 4, thr, keys, 0, 1, N_THERM)
    _, series = jc.emulate(spins, 4, thr, keys, N_THERM, N_MEAS, 2)
    assert_exact(replica_statistics(series, g), exact_4x4(all_4x4, g, beta))


def test_importing_critmc_does_not_import_numba_cuda():
    code = (
        "import sys, critmc, critmc.kernels.j1j2_cuda as jc; jc.threshold_table(1.0, -1.0, 0.5); "
        "sys.exit(any(m == 'numba.cuda' or m.startswith('numba.cuda.') for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# -- the kernels in the CUDA simulator (subprocess) --------------------------------------------
SIM_SCRIPT = r"""
import json, sys
try:
    from numba import cuda
    from critmc.kernels import j1j2_cuda as jc
    assert jc.cuda_available() and jc.simulated()
except Exception as exc:
    print("no simulator:", repr(exc))
    sys.exit(77)
import numpy as np

res = {}
L, g, beta = 4, [0.0, 0.56, 0.62], [0.4, 0.8, 1.0]
keys = [jc.chain_key(3, i) for i in range(3)]
kw = dict(threads_per_block=3, max_blocks=2)  # several threads per block, grid-stride loops
whole = jc.GpuJ1J2Batch(L, g, beta, keys, **kw)
start = whole.state()
res["random_start"] = bool(np.array_equal(start, [jc.random_spins(L, k) for k in keys]))
series = whole.run(6, 2)
state = whole.state()
host = whole.host_sums()
res["sums"] = all(np.array_equal(whole.verify()[k], host[k]) for k in jc.KEYS)
res["last_measurement"] = all(np.array_equal(series[k][:, -1], host[k]) for k in jc.KEYS)
res["sweeps_done"] = whole.sweeps_done.tolist()
emu_state, emu = jc.emulate(start, L, whole.thresholds, whole.keys, 0, 6, 2)
res["emulator"] = bool(np.array_equal(state, emu_state)) and all(
    np.array_equal(series[k], emu[k]) for k in jc.KEYS
)
ref = jc.reference_sweeps(start, L, whole.thresholds, whole.keys, [0, 0, 0], 12)
res["reference"] = bool(np.array_equal(state, ref))
res["moved"] = not np.array_equal(state, start)

again = jc.GpuJ1J2Batch(L, g, beta, keys, threads_per_block=5, max_blocks=1)
s2 = again.run(6, 2)
res["deterministic"] = bool(np.array_equal(again.state(), state)) and all(
    np.array_equal(series[k], s2[k]) for k in jc.KEYS
)
other = jc.GpuJ1J2Batch(L, g, beta, [jc.chain_key(4, i) for i in range(3)], **kw)
other.sweep(12)
res["seed_matters"] = not np.array_equal(other.state(), state)

# resume from (spins, sweeps done), in another batch composition and order
first = jc.GpuJ1J2Batch(L, g, beta, keys, **kw)
a = first.run(2, 2)
order = [2, 0]
second = jc.GpuJ1J2Batch(
    L, [g[i] for i in order], [beta[i] for i in order], [keys[i] for i in order],
    start=first.state()[order], sweeps_done=first.sweeps_done[order], **kw
)
b = second.run(4, 2)
res["resume"] = bool(np.array_equal(second.state(), state[order])) and all(
    np.array_equal(np.concatenate([a[k][order], b[k]], axis=1), series[k][order]) for k in jc.KEYS
)
second.set_state(start[order], sweeps_done=0)
second.sweep(12)
res["set_state"] = bool(np.array_equal(second.state(), state[order]))

block = jc.GpuJ1J2Batch(L, g, beta, keys, mode="block", threads_per_block=3)
s3 = block.run(6, 2)
res["block_mode"] = bool(np.array_equal(block.state(), state)) and all(
    np.array_equal(series[k], s3[k]) for k in jc.KEYS
)

late = (1 << 32) - 1  # the sweep counter crosses 2^32
six = jc.GpuJ1J2Batch(6, 0.62, 1.0, [(1, 2), (3, 4)], start="stripe", sweeps_done=late, **kw)
before = six.sums()
res["stripe_start"] = [before["Mx"].tolist(), before["My"].tolist(), before["A"].tolist()]
s6 = six.run(1, 2)
stripes = six.model.px.astype(np.int8)[None].repeat(2, 0)
emu_state, emu = jc.emulate(stripes, 6, six.thresholds, six.keys, late, 1, 2)
res["L6"] = bool(np.array_equal(six.state(), emu_state)) and all(
    np.array_equal(s6[k], emu[k]) for k in jc.KEYS
)
res["L6_verify"] = bool(six.verify()["A"].shape == (2,))
print("RESULT " + json.dumps(res))
"""


def run_simulated(args, cwd=None):
    env = {**os.environ, "NUMBA_ENABLE_CUDASIM": "1"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "experiments"), env.get("PYTHONPATH", "")]
    )
    proc = subprocess.run(
        [sys.executable, *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=600
    )
    if proc.returncode == 77:
        pytest.skip(f"the Numba CUDA simulator is not available ({proc.stdout.strip()[-200:]})")
    return proc


@pytest.fixture(scope="module")
def sim():
    proc = run_simulated(["-c", SIM_SCRIPT])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


def test_simulator_device_sums_equal_host_recomputation(sim):
    assert sim["random_start"] and sim["moved"]
    assert sim["sums"] and sim["last_measurement"]
    assert sim["sweeps_done"] == [12, 12, 12]
    assert sim["stripe_start"] == [[36, 36], [0, 0], [0, 0]] and sim["L6_verify"]


def test_simulator_kernels_equal_emulator_and_reference(sim):
    assert sim["emulator"] and sim["reference"] and sim["L6"]


def test_simulator_runs_are_deterministic(sim):
    assert sim["deterministic"] and sim["seed_matters"] and sim["block_mode"]


def test_simulator_resume_is_bit_identical(sim):
    assert sim["resume"] and sim["set_state"]


E13_SCRIPT = r"""
import json, sys
from pathlib import Path
try:
    from critmc.kernels import j1j2_cuda as jc
    assert jc.cuda_available() and jc.simulated()
except Exception as exc:
    print("no simulator:", repr(exc))
    sys.exit(77)
import numpy as np
import e13_j1j2 as e13
import e13_compare
from critmc.io import load_npz

tmp = Path(sys.argv[1])
cfg = {"name": "t", "seed": 7, "updates": "heatbath", "tasks": [
    {"g": 0.62, "L": 4, "T": [1.0, 1.1], "therm": 8, "sweeps": 160, "every": 2},
    {"g": 0.5, "L": 4, "T": [1.3], "therm": 4, "sweeps": 60, "every": 2},
    {"g": 0.62, "L": 6, "T": [1.0], "therm": 4, "sweeps": 16, "every": 4}]}
config = tmp / "config.json"
config.write_text(json.dumps(cfg))

def run(out, *extra):
    return e13.main(["run", str(config), "--out", str(tmp / out), "--backend", "cuda", *extra])

res = {"whole": run("whole", "--chunk-sweeps", "100000")}
# chunks that do not divide the chains, cross the end of the thermalisation and of chains
res["parts"] = [
    run("parts", "--chunk-sweeps", str(n), "--max-chunks", "1") for n in (6, 50, 14, 70, 1000)
]
same = True
files = sorted((tmp / "whole" / "t" / "chains").glob("*.npz"))
for path in files:
    a, ma = load_npz(path)
    b, mb = load_npz(tmp / "parts" / "t" / "chains" / path.name)
    same &= sorted(a) == sorted(b)
    same &= all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
    same &= ma["rng"] == mb["rng"] and ma["running"] == mb["running"]
    same &= ma["complete"] and mb["complete"]
    same &= ma["chain"] == mb["chain"] and ma["progress"]["meas"] == mb["progress"]["meas"]
res["n_files"] = len(files)
res["bit_identical"] = bool(same)
arrays, meta = load_npz(tmp / "whole" / "t" / "chains" / "g0.62_L4_T1.1.npz")
res["chain_meta"] = {k: meta["chain"].get(k) for k in ("backend", "rng", "algorithm", "keys")}
res["rng_meta"] = meta["rng"]
res["dtypes"] = sorted({str(arrays[k].dtype) for k in ("A", "B", "Mx", "My")})
res["n_meas"] = len(arrays["A"])
res["spins_shape"] = list(arrays["spins"].shape)
# the file is the chain (seed, g index, L, T index), reproducible on its own
key = jc.chain_key(7, 0, 4, 1)
thr = jc.threshold_table(1 / 1.1, -1.0, 0.62)[None]
spins, _ = jc.emulate(jc.random_spins(4, key), 4, thr, [key], 0, 1, 8)
spins, series = jc.emulate(spins, 4, thr, [key], 8, 80, 2)
res["standalone"] = bool(np.array_equal(spins[0], arrays["spins"])) and all(
    np.array_equal(series[k][0], arrays[k]) for k in ("A", "B", "Mx", "My")
)
status = json.loads((tmp / "whole" / "t" / "status.json").read_text())
states = sorted({r["state"] for r in status["chains"].values()})
res["status"] = [status.get("backend"), status["fraction_done"], states]
# a longer target extends the chains
cfg["tasks"][0]["sweeps"] = 200
config.write_text(json.dumps(cfg))
res["extend"] = run("parts", "--chunk-sweeps", "1000")
res["extended_meas"] = len(load_npz(tmp / "parts" / "t" / "chains" / "g0.62_L4_T1.npz")[0]["A"])
cfg["tasks"][0]["sweeps"] = 160
config.write_text(json.dumps(cfg))
# the cpu backend refuses cuda checkpoints and vice versa; nothing is modified
before = {p.name: p.read_bytes() for p in files}
res["cpu_on_cuda"] = e13.main(["run", str(config), "--out", str(tmp / "whole")])
res["cpu"] = e13.main(["run", str(config), "--out", str(tmp / "cpu"), "--workers", "1"])
res["cuda_on_cpu"] = run("cpu")
res["untouched"] = before == {p.name: p.read_bytes() for p in files}
cfg["updates"] = "metropolis-random"
config.write_text(json.dumps(cfg))
res["metropolis"] = run("other")
cfg["updates"] = "heatbath"
config.write_text(json.dumps(cfg))
# analysis and comparison read cuda chains like cpu chains
res["analyze"] = e13.main(
    ["analyze", str(config), "--out", str(tmp / "whole"), "--no-plots", "--blocks", "4"]
)
analysis = json.loads((tmp / "whole" / "t" / "analysis.json").read_text())
res["analysed"] = sorted(c["status"] for c in analysis["chains"])
res["compare_self"] = e13_compare.main(
    [str(tmp / "whole" / "t"), str(tmp / "parts" / "t" / "chains")]
)
rows = e13_compare.compare(str(tmp / "whole" / "t"), str(tmp / "cpu" / "t"))
res["compare_rows"] = [[r["name"], list(r["backends"]), "z" in r] for r in rows]
print("RESULT " + json.dumps(res))
"""


@pytest.fixture(scope="module")
def e13_sim(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e13_cuda")
    proc = run_simulated(["-c", E13_SCRIPT, str(tmp)])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :]), proc.stdout + proc.stderr


def test_e13_cuda_run_resumes_bit_identically(e13_sim):
    res, _ = e13_sim
    assert res["whole"] == 0 and res["parts"] == [0] * 5
    assert res["n_files"] == 4 and res["bit_identical"] and res["standalone"]
    assert res["extend"] == 0 and res["extended_meas"] == 100
    assert res["status"] == ["cuda", 1.0, ["done"]]


def test_e13_cuda_chain_files_keep_the_cpu_format(e13_sim):
    res, _ = e13_sim
    assert res["chain_meta"] == {
        "backend": "cuda",
        "rng": "philox4x32-10",
        "algorithm": "checkerboard4-heatbath",
        "keys": [0, 4, 1],
    }
    assert res["rng_meta"]["bit_generator"] == "philox4x32-10"
    assert res["rng_meta"]["sweeps_done"] == 168 and len(res["rng_meta"]["key"]) == 2
    assert res["dtypes"] == ["int16"] and res["n_meas"] == 80 and res["spins_shape"] == [16]
    assert res["analyze"] == 0 and res["analysed"] == ["complete"] * 4
    assert res["compare_self"] == 0
    assert res["compare_rows"][1] == ["g0.62_L4_T1", ["cuda", "cpu"], True]


def test_e13_backends_never_share_checkpoints(e13_sim):
    res, output = e13_sim
    assert res["cpu"] == 0 and res["cpu_on_cuda"] == 2 and res["cuda_on_cpu"] == 2
    assert res["untouched"] and res["metropolis"] == 2
    assert "was written by the cuda backend and cannot be continued with --backend cpu" in output
    assert "was written by the cpu backend and cannot be continued with --backend cuda" in output
    assert 'implements "updates": "heatbath" only' in output


def test_e13_cuda_backend_without_a_device_is_refused(tmp_path, capsys):
    if jc.cuda_available():
        pytest.skip("a CUDA device (or the simulator) is available")
    sys.path.insert(0, str(ROOT / "experiments"))
    import e13_j1j2 as e13

    task = {"g": 0.62, "L": 4, "T": [1.0], "therm": 2, "sweeps": 4, "every": 2}
    cfg = {"name": "t", "seed": 7, "tasks": [task]}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    args = ["run", str(tmp_path / "c.json"), "--out", str(tmp_path), "--backend", "cuda"]
    assert e13.main(args) == 2
    assert "needs Numba CUDA and a CUDA device" in capsys.readouterr().err
    assert not (tmp_path / "t").exists()


# -- a real CUDA device ----------------------------------------------------------------------
def _real_gpu() -> bool:
    return jc.cuda_available() and not jc.simulated()


gpu = pytest.mark.skipif(not _real_gpu(), reason="needs a CUDA device")


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["colour", "block"])
def test_gpu_matches_enumeration_4x4(all_4x4, mode):  # noqa: F811
    """<e>, <e^2>, <m2>, <m4> of all (g, beta) cases in one batch, 64 chains per case."""
    cases = [c for c in CASES for _ in range(N_REPLICAS)]
    spins, thr, keys = batch_inputs(4, cases, seed=5)
    batch = jc.GpuJ1J2Batch(4, [g for g, _ in cases], [b for _, b in cases], keys, mode=mode)
    np.testing.assert_array_equal(batch.state(), spins)
    np.testing.assert_array_equal(batch.thresholds, thr)
    batch.sweep(N_THERM)
    series = batch.run(N_MEAS, 2)
    batch.verify()
    for i, (g, beta) in enumerate(CASES):
        rows = slice(i * N_REPLICAS, (i + 1) * N_REPLICAS)
        stats = replica_statistics({k: v[rows] for k, v in series.items()}, g)
        assert_exact(stats, exact_4x4(all_4x4, g, beta))
    # and the device reproduces the host execution of the same code bit for bit
    rows = slice(0, 6 * N_REPLICAS, 37)
    emu, _ = jc.emulate(spins[rows], 4, thr[rows], keys[rows], 0, 1, N_THERM)
    _, emu_series = jc.emulate(emu, 4, thr[rows], keys[rows], N_THERM, 200, 2)
    for key in jc.KEYS:
        np.testing.assert_array_equal(series[key][rows, :200], emu_series[key], err_msg=key)


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("L", [64, 256])
def test_gpu_sums_and_trajectory(L):
    g, beta = [0.0, 0.56, 0.62, 0.62, 1.0], [0.44, 0.8, 0.95, 1.2, 0.5]
    keys = [jc.chain_key(9, L, i) for i in range(5)]
    batch = jc.GpuJ1J2Batch(L, g, beta, keys)
    start = batch.state()
    series = batch.run(5, 3)
    device, host = batch.verify(), batch.host_sums()
    for key in jc.KEYS:
        np.testing.assert_array_equal(device[key], host[key])
        np.testing.assert_array_equal(series[key][:, -1], host[key])
    emu_state, emu = jc.emulate(start, L, batch.thresholds, batch.keys, 0, 5, 3)
    np.testing.assert_array_equal(batch.state(), emu_state)
    for key in jc.KEYS:
        np.testing.assert_array_equal(series[key], emu[key], err_msg=key)
    # resume in 'block' mode from (spins, sweeps done): the same chain continues
    more = batch.run(2, 3)
    block = jc.GpuJ1J2Batch(L, g, beta, keys, start=emu_state, sweeps_done=15, mode="block")
    again = block.run(2, 3)
    np.testing.assert_array_equal(block.state(), batch.state())
    for key in jc.KEYS:
        np.testing.assert_array_equal(more[key], again[key], err_msg=key)
