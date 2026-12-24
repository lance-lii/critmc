"""The frustrated J1-J2 Ising model: geometry, exact checks, bookkeeping and tooling.

``H = J1 A + J2 B`` with ``J1 = -1`` and ``J2 = g``.  MC averages are compared with
exact enumeration of all 2^16 states of the 4 x 4 torus; tolerance and error
estimate follow tests/test_kernels.py.
"""

import copy
from collections import Counter

import numpy as np
import pytest
from conftest import assert_consistent

from critmc import J1J2, Ising, Simulation, build_model, square, square_nnn
from critmc.cli import main
from critmc.exact import enumeration, kaufman
from critmc.exact.onsager import BETA_C
from critmc.kernels import ising as k_ising
from critmc.kernels import j1j2 as k_j1j2
from critmc.reweight import MultiHistogram, Reweighter, binder_ratio, energy_cumulant
from critmc.runner import Task, run_task, run_tasks
from critmc.sim import TimeSeries
from critmc.stats import jackknife


@pytest.fixture(scope="module")
def all_4x4():
    """``(A, B, M, Mx, My)`` of every configuration of the 4 x 4 torus."""
    lat, _, bonds2 = square_nnn(4)
    n = lat.n_sites
    states = np.arange(1 << n, dtype=np.int64)
    s = 2 * ((states[:, None] >> np.arange(n)) & 1) - 1
    px = 1 - 2 * (lat.coords[:, 0] % 2)
    py = 1 - 2 * (lat.coords[:, 1] % 2)
    a = np.sum(s[:, lat.bonds[:, 0]] * s[:, lat.bonds[:, 1]], axis=1)
    b = np.sum(s[:, bonds2[:, 0]] * s[:, bonds2[:, 1]], axis=1)
    return a, b, s.sum(axis=1), s @ px, s @ py


def exact_4x4(all_4x4, g, beta):
    """Exact ``<e>, <e^2>, <m2>, <m4>`` (per site, stripe order parameter) at ``(g, beta)``."""
    a, b, _, mx, my = all_4x4
    n = 16
    energy = -a + g * b
    log_w = -beta * energy
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    m2 = (mx**2 + my**2) / n**2
    e = energy / n
    return {"e": w @ e, "e2": w @ e**2, "m2": w @ m2, "m4": w @ m2**2}


# -- geometry ------------------------------------------------------------------
@pytest.mark.parametrize("L", [4, 6, 8])
def test_diagonal_neighbours(L):
    lat, nbr2, bonds2 = square_nnn(L)
    n = lat.n_sites
    assert nbr2.shape == (n, 4) and bonds2.shape == (2 * n, 2)
    for i in range(n):
        for k in range(4):
            assert nbr2[nbr2[i, k], k ^ 1] == i  # opposite columns point back
    d = (lat.coords[nbr2] - lat.coords[:, None, :] + 1) % L - 1
    np.testing.assert_array_equal(d[0], [[1, 1], [-1, -1], [1, -1], [-1, 1]])
    assert np.all(np.abs(d) == 1)
    # every diagonal pair exactly once, and four distinct diagonal neighbours per site
    pairs = Counter(tuple(sorted(p)) for p in bonds2.tolist())
    assert len(pairs) == 2 * n and set(pairs.values()) == {1}
    assert all(len(set(row)) == 4 for row in nbr2.tolist())


@pytest.mark.parametrize("L", [-2, 0, 1, 2, 3, 5, 7])
def test_invalid_sizes_are_refused(L):
    with pytest.raises(ValueError, match="even L >= 4"):
        J1J2(L, 0.5)
    with pytest.raises(ValueError, match="even L >= 4"):
        square_nnn(L)


@pytest.mark.parametrize("kw", [dict(g=np.nan), dict(g=np.inf), dict(g=0.5, J1=0.0)])
def test_invalid_couplings_are_refused(kw):
    with pytest.raises(ValueError, match="finite"):
        J1J2(4, **kw)


def test_unsupported_updates_are_refused():
    for updates in ("wolff", "sw", "overrelax", "heatbath+wolff"):
        with pytest.raises(ValueError, match="does not support"):
            Simulation(J1J2(4, 0.5), 0.5, updates)


def test_typewriter_metropolis_is_refused_only_at_g_zero():
    """At g = 0 typewriter sweeps have closed cycles s <-> -s (every flip forced)."""
    lat = square(8)
    x, y = lat.coords[:, 0], lat.coords[:, 1]
    trap = np.where(x - y > 0, 1, -1).astype(np.int8)
    # the trap, shown with the unguarded Ising kernel: every spin flips every sweep
    ts = Simulation(Ising(lat), 0.44, "metropolis", seed=1, state=trap).run(200)
    assert ts.meta["acceptance"] == 1.0 and np.ptp(ts["E"]) == 0
    for updates in ("metropolis", "2*metropolis"):
        with pytest.raises(ValueError, match="not ergodic"):
            Simulation(J1J2(8, 0.0), 0.44, updates, seed=1)
    for g, updates in [(0.0, "metropolis-random"), (0.0, "heatbath"), (0.0, "metropolis+heatbath")]:
        Simulation(J1J2(8, g), 0.44, updates, seed=1)
    # g != 0 (irreducible on 4 x 4 by exact reachability): the same state escapes at once
    ts = Simulation(J1J2(8, 0.5), 0.44, "metropolis", seed=1, state=trap).run(200)
    assert np.ptp(ts["E"]) > 0 and ts.meta["acceptance"] < 1.0


# -- exact results on 4 x 4 ----------------------------------------------------
CASES = [
    (g, beta, updates)
    for g in (0.0, 0.56, 1.0)
    for beta in (0.3, 0.8)
    for updates in ("metropolis-random", "heatbath", "metropolis")
    if not (g == 0.0 and updates == "metropolis")
]


@pytest.mark.parametrize("g, beta, updates", CASES)
def test_matches_enumeration_4x4(all_4x4, g, beta, updates):
    exact = exact_4x4(all_4x4, g, beta)
    sim = Simulation(J1J2(4, g), beta, updates, seed=17)
    sim.thermalize(2000)
    ts = sim.run(100_000)
    assert_consistent(ts["e"], exact["e"])
    assert_consistent(ts["e"] ** 2, exact["e2"])
    assert_consistent(ts["m2"], exact["m2"])
    assert_consistent(ts["m4"], exact["m4"])


def test_reweighting_in_beta_and_g(all_4x4):
    """``A`` and ``B`` per sample give averages at another ``(beta, g)``."""
    beta0, g0, beta1, g1 = 0.5, 0.56, 0.55, 0.62
    sim = Simulation(J1J2(4, g0), beta0, "heatbath", seed=5)
    sim.thermalize(1000)
    ts = sim.run(200_000)
    a = ts["A"].astype(float)
    b = ts["B"].astype(float)

    def reweighted(a, b):
        e0 = -a + g0 * b
        e1 = -a + g1 * b
        log_w = -(beta1 * e1 - beta0 * e0)
        w = np.exp(log_w - log_w.max())
        return w @ e1 / w.sum() / 16

    res = jackknife(reweighted, a, b, n_blocks=64)
    exact = exact_4x4(all_4x4, g1, beta1)["e"]
    assert abs(res.value - exact) < 4.5 * res.error


# -- g = 0 is the ferromagnetic Ising model --------------------------------------
def test_g_zero_energy_function_equals_ising():
    rng = np.random.default_rng(0)
    model = J1J2(6, 0.0)
    ising = Ising(square(6))
    for _ in range(20):
        s = (2 * rng.integers(0, 2, 36) - 1).astype(np.int8)
        assert model.energy(s) == ising.energy(s)


def test_g_zero_enumeration_equals_ising(all_4x4):
    jd = enumeration.ising_joint_dos(square(4))
    for beta in (0.2, 0.44, 0.9):
        exact = jd.average(beta, lambda e, m: e) / 16
        assert exact_4x4(all_4x4, 0.0, beta)["e"] == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("updates", ["metropolis-random", "heatbath"])
def test_g_zero_trajectory_is_the_ising_trajectory(updates):
    """Same seed, same tables, same random numbers: the chains are bit-identical."""
    a = Simulation(J1J2(8, 0.0), 0.4, updates, seed=9).run(300)
    b = Simulation(Ising(square(8)), 0.4, updates, seed=9).run(300)
    np.testing.assert_array_equal(a["E"], b["E"])
    np.testing.assert_array_equal(a["M"], b["M"])


@pytest.mark.parametrize("beta", [BETA_C, 0.3])
def test_g_zero_matches_kaufman_16x16(beta):
    sim = Simulation(J1J2(16, 0.0), beta, "heatbath", seed=2)
    sim.thermalize(2000)
    ts = sim.run(60_000)
    assert_consistent(ts["e"], float(kaufman.energy(beta, 16)))


# -- bookkeeping -----------------------------------------------------------------
@pytest.mark.parametrize("updates", ["metropolis", "metropolis-random", "heatbath"])
def test_incremental_sums_equal_recomputation(updates):
    model = J1J2(8, 0.7)
    sim = Simulation(model, 0.6, updates, seed=3)
    sim.thermalize(100)
    ts = sim.run(500)
    s = sim.state
    a, b = model.bond_sums(s)
    expected = {
        "A": a,
        "B": b,
        "M": int(s.sum()),
        "Mx": int(s @ model.px),
        "My": int(s @ model.py),
    }
    assert sim.running == expected
    for key, value in expected.items():
        assert ts[key][-1] == value and ts[key].dtype == np.int64
    assert ts["E"][-1] == pytest.approx(model.energy(s), abs=1e-12)
    assert a == k_ising.bond_energy(s, square(8).bonds) * -1
    assert b == k_j1j2.bond_sum(s, model.bonds2)


# -- ground states -------------------------------------------------------------
@pytest.mark.parametrize("g", [0.0, 0.25, 0.5, 0.56, 1.0, 2.0])
def test_ground_state_energies(g):
    model = J1J2(8, g)
    n = model.n_sites
    ferro = np.ones(n, dtype=np.int8)
    assert model.energy(ferro) / n == pytest.approx(-2.0 + 2.0 * g)  # 2 J1 + 2 J2
    assert model.energy(-ferro) / n == pytest.approx(-2.0 + 2.0 * g)
    for stripe in (model.px, model.py, -model.px, -model.py):
        assert model.energy(stripe.astype(np.int8)) / n == pytest.approx(-2.0 * g)  # A = 0
    neel = (model.px * model.py).astype(np.int8)
    assert model.energy(neel) / n == pytest.approx(2.0 + 2.0 * g)


def test_ground_state_is_ferro_below_half_and_stripe_above(all_4x4):
    a, b, *_ = all_4x4
    for g in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        assert np.min(-a + g * b) / 16 == pytest.approx(min(-2.0 + 2.0 * g, -2.0 * g))


@pytest.mark.parametrize("g", [0.25, 1.0])
@pytest.mark.parametrize("updates", ["metropolis-random", "heatbath"])
def test_annealing_finds_the_right_ground_state(g, updates):
    model = J1J2(8, g)
    state = None
    for beta in np.linspace(0.2, 4.0, 20):
        sim = Simulation(model, beta, updates, seed=3, state=state)
        sim.run(100)
        state = sim.state
    ts = Simulation(model, 4.0, updates, seed=4, state=state).run(200)
    assert ts["e"].mean() == pytest.approx(min(-2.0 + 2.0 * g, -2.0 * g), abs=0.02)
    if g < 0.5:
        assert ts["m2"].mean() < 0.05 and np.abs(ts["m"]).mean() > 0.95
    else:
        assert ts["m2"].mean() > 0.95 and np.abs(ts["m"]).mean() < 0.05


# -- observables and cumulants -------------------------------------------------------
def test_derived_observables():
    ts = Simulation(J1J2(8, 0.6), 0.5, "heatbath", seed=1, start="stripe").run(50)
    n = 64
    np.testing.assert_allclose(ts["e"], (-ts["A"] + 0.6 * ts["B"]) / n)
    np.testing.assert_allclose(ts["a"], ts["A"] / n)
    np.testing.assert_allclose(ts["b"], ts["B"] / n)
    np.testing.assert_allclose(ts["m"], ts["M"] / n)
    np.testing.assert_allclose(ts["m2"], (ts["Mx"] ** 2 + ts["My"] ** 2) / n**2)
    np.testing.assert_allclose(ts["m4"], ts["m2"] ** 2)
    np.testing.assert_allclose(ts["absm"], np.hypot(ts["Mx"], ts["My"]) / n)


def test_binder_ratio_and_energy_cumulant():
    rng = np.random.default_rng(1)
    ordered = np.ones(1000)
    assert binder_ratio(ordered, ordered, 2) == 1.0
    assert binder_ratio(ordered, ordered, 1) == 1.0
    assert energy_cumulant(np.full(100, -3.0)) == pytest.approx(2.0 / 3.0)
    # Gaussian fluctuations of an n-component order parameter give U = 0
    for n in (1, 2, 3):
        v = rng.standard_normal((400_000, n))
        m2 = np.sum(v * v, axis=1)
        assert binder_ratio(m2, m2**2, n) == pytest.approx(0.0, abs=0.04)  # ~3 sigma
    # n = 1 is 3/2 times the U4 of canonical_observables; weights give weighted means
    m = rng.standard_normal(1000) + 1.0
    u4 = 1.0 - np.mean(m**4) / (3.0 * np.mean(m**2) ** 2)
    assert binder_ratio(m**2, m**4, 1) == pytest.approx(1.5 * u4)
    w = np.full(1000, 1e-3)
    assert binder_ratio(m**2, m**4, 2, weights=w) == pytest.approx(binder_ratio(m**2, m**4, 2))
    assert energy_cumulant(m, weights=w) == pytest.approx(energy_cumulant(m))
    with pytest.raises(ValueError):
        binder_ratio(m**2, m**4, 0)


def test_cumulants_from_a_time_series(all_4x4):
    ts = Simulation(J1J2(4, 0.56), 0.8, "heatbath", seed=8).run(100_000)
    ex = exact_4x4(all_4x4, 0.56, 0.8)
    a, b, _, mx, my = all_4x4
    energy = -a + 0.56 * b
    w = np.exp(-0.8 * (energy - energy.min()))
    w /= w.sum()
    exact_v = 1.0 - (w @ energy**4) / (3.0 * (w @ energy**2) ** 2)
    exact_u = 2.0 * (1.0 - ex["m4"] / (2.0 * ex["m2"] ** 2))
    u = jackknife(lambda m2, m4: binder_ratio(m2, m4, 2), ts["m2"], ts["m4"], n_blocks=64)
    v = jackknife(energy_cumulant, ts["E"], n_blocks=64)
    assert abs(u.value - exact_u) < 4.5 * u.error
    assert abs(v.value - exact_v) < 4.5 * v.error


# -- tooling -----------------------------------------------------------------------
def test_spec_round_trip_and_runner(tmp_path):
    spec = J1J2(6, 0.56).spec()
    assert spec == {"model": "j1j2", "lattice": "square", "L": 6, "g": 0.56, "J1": -1.0}
    rebuilt = build_model(spec)
    assert isinstance(rebuilt, J1J2)
    assert (rebuilt.g, rebuilt.J2, rebuilt.lattice.L) == (0.56, 0.56, 6)
    task = Task(spec, 0.5, "metropolis-random", n_therm=50, n_meas=300, seed=1, name="j")
    first = run_tasks([task], workers=1, out_dir=tmp_path, progress=False)[0]
    again = run_tasks([task], workers=1, out_dir=tmp_path, progress=False)[0]  # cached
    np.testing.assert_array_equal(first["E"], again["E"])
    np.testing.assert_array_equal(first["m2"], run_task(task)["m2"])
    loaded = TimeSeries.load(tmp_path / "j.npz")
    for key in ("A", "B", "M", "Mx", "My", "E"):
        np.testing.assert_array_equal(loaded[key], first[key])
    assert loaded.meta["g"] == 0.56 and loaded.meta["n_bonds2"] == 72


@pytest.mark.parametrize("shape", [[4, 8], [8, 4], [8, 8], [4], [4, 4, 4], []])
def test_a_spec_with_a_shape_other_than_L_by_L_is_refused(shape):
    with pytest.raises(ValueError, match="L x L"):
        build_model({**J1J2(4, 0.56).spec(), "shape": shape})


def test_a_spec_may_state_the_L_by_L_shape():
    model = build_model({**J1J2(4, 0.56).spec(), "shape": [4, 4]})
    assert model.lattice.shape == (4, 4)


def test_chain_continues_from_a_saved_state():
    """Restarting from a saved state and random stream continues the very same chain."""
    model = J1J2(6, 0.7)
    whole = Simulation(model, 0.6, "metropolis-random+heatbath", seed=4)
    whole.run(200)
    rng = copy.deepcopy(whole.rng)
    resumed = Simulation(model, 0.6, "metropolis-random+heatbath", seed=rng, state=whole.state)
    assert resumed.running == whole.running
    for key in ("E", "A", "B", "Mx", "My"):
        np.testing.assert_array_equal(resumed.run(100)[key], whole.run(100)[key])


def test_reweighting_tools_accept_the_energy_series():
    betas = (0.5, 0.6)
    model = J1J2(4, 0.56)
    runs = [Simulation(model, b, "heatbath", seed=k).run(20_000) for k, b in enumerate(betas)]
    rw = Reweighter(runs[0]["E"], 0.5, {"m2": runs[0]["m2"]})
    mh = MultiHistogram([r["E"] for r in runs], betas, [{"m2": r["m2"]} for r in runs])
    assert mh.converged
    for value in (rw.mean("m2", 0.55), mh.mean("m2", 0.55)):
        assert 0.0 < value < 1.0


def test_command_line(capsys):
    fast = ["simulate", "--model", "j1j2", "--L", "8", "--therm", "50", "--meas", "400"]
    assert main([*fast, "--g", "0.56", "--updates", "heatbath", "--T", "2.0"]) == 0
    out = capsys.readouterr().out
    assert "J1-J2(g=0.56)" in out and "<m2>" in out
    for bad, message in [
        (["--L", "7"], "even L >= 4"),
        (["--lattice", "cubic"], "needs --lattice square"),
        (["--updates", "metropolis"], "not ergodic"),  # g = 0 by default
        (["--updates", "wolff"], "does not support"),
    ]:
        with pytest.raises(SystemExit) as info:
            main([*fast, *bad])
        assert info.value.code == 2 and message in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["simulate", "--g", "0.5"])  # --g belongs to --model j1j2
    assert "applies to --model j1j2 only" in capsys.readouterr().err
