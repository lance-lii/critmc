"""experiments/e13_fieldmix.py: generalized field mixing (Sun & Fan) on E13 J1-J2 chains."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from critmc import J1J2, Simulation, square_nnn

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))  # the scripts import their helpers as `common`
e13 = importlib.import_module("e13_j1j2")
fm = importlib.import_module("e13_fieldmix")

SMOKE = EXPERIMENTS / "e13_configs" / "smoke.json"


def synthetic(n, seed, s_star=0.4, p_plus=0.4, n_sites=1024, beta=1.0, g=0.6):
    """Two Gaussian phases in the (E1, E2) plane, equally wide along Q = E2 - s* E1.

    The covariances differ by ``c (p v^T + v p^T)`` with ``v = (-s*, 1)`` and ``p = (1, s*)``
    (``p . v = 0``).  The two projected variances are therefore equal at s = s* only, and they
    differ linearly in s - s*.  Reweighting by ``exp(-beta (g' - g) B)`` tilts each Gaussian:
    the covariances stay the same, the means shift by ``lam Sigma[:, 1]``, and the weights
    change by ``exp(lam mu_2 + lam^2 Sigma_22 / 2)``, with ``lam = -beta (g' - g) N``.  At the g'
    where the weights are equal, P(Q~) at s* is exactly symmetric.  Returns A, B, that g' and
    U_Q there.
    """
    v, p, c = np.array([-s_star, 1.0]), np.array([1.0, s_star]), 7e-4
    cov_m = np.array([[1.6e-3, 2e-4], [2e-4, 1.2e-3]])
    cov_p = cov_m + c * (np.outer(p, v) + np.outer(v, p))
    mu_m, mu_p = np.array([0.30, -1.20]), np.array([0.40, -0.80])
    rng = np.random.default_rng(seed)
    plus = rng.random(n) < p_plus
    x = np.where(
        plus[:, None],
        rng.multivariate_normal(mu_p, cov_p, n),
        rng.multivariate_normal(mu_m, cov_m, n),
    )
    a2, a1 = 0.5 * (cov_p[1, 1] - cov_m[1, 1]), mu_p[1] - mu_m[1]
    a0 = np.log(p_plus / (1 - p_plus))
    lam = (-a1 + np.sqrt(a1 * a1 - 4 * a2 * a0)) / (2 * a2)
    delta = v @ ((mu_p + lam * cov_p[:, 1]) - (mu_m + lam * cov_m[:, 1]))
    var = v @ cov_m @ v
    q2 = delta**2 / 4 + var
    q4 = delta**4 / 16 + 1.5 * delta**2 * var + 3 * var**2
    return n_sites * x[:, 0], n_sites * x[:, 1], g - lam / (beta * n_sites), 1 - q4 / (3 * q2 * q2)


def test_synthetic_mixture_recovers_s_g_and_U():
    a, b, g_exact, u_exact = synthetic(80_000, seed=3)
    opts = fm.Options(blocks=6)
    se = fm.SizeEnsembles([a], [b], [1.0], g=0.6, J1=-1.0, n_sites=1024, opts=opts)
    (rec,) = se.analyze([1.0])
    m = rec["mixed"]
    assert m["flags"] == [] and m["replicate_failures"] == 0
    assert abs(m["s"] - 0.4) < 0.04 and m["ds"] < 0.03
    assert abs(m["g_c"] - g_exact) < 4 * m["dg_c"] + 2e-6
    assert abs(m["U_Q"] - u_exact) < max(4 * m["dU_Q"], 2e-3)
    assert abs(m["full"]["skewness"]) < 1e-8  # g_c is a root of <Q~^3>
    assert m["full"]["D"] < 0.03 and m["full"]["ess_fraction"] > 0.5
    # s = 0 is not the symmetric direction: same third-moment condition, asymmetric histogram
    z = rec["s0"]
    assert z["full"]["D"] > 5 * m["full"]["D"] and abs(z["full"]["skewness"]) < 1e-8
    h = rec["histogram"]
    assert np.allclose(h["Q"], -np.asarray(h["Q"])[::-1])
    assert h["bin_width"] == pytest.approx(0.1 * m["full"]["sigma_Q"])
    assert np.sum(h["P"]) * h["bin_width"] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.isfinite(h["dP"]))
    # r only rescales Q: U_Q and D are invariant under Q -> Q / (1 - r s)
    ens = se.ensemble(se.mbar(None), None, 1.0)
    p1 = ens.point(m["full"]["s"], m["full"]["g_c"])
    d1, d2 = ens.d1.copy(), ens.d2.copy()
    ens.d1, ens.d2 = d1 / 0.7, d2 / 0.7  # Q -> Q / (1 - r s) with 1 - r s = 0.7
    p2 = ens.point(m["full"]["s"], m["full"]["g_c"])
    assert p2["U_Q"] == pytest.approx(p1["U_Q"], rel=1e-12)
    assert p2["D"] == pytest.approx(p1["D"], abs=1e-12)
    assert p2["sigma_Q"] == pytest.approx(p1["sigma_Q"] / 0.7, rel=1e-12)


def exact_q_moments(beta, g, s, L=4):
    """``<Q>`` and ``U_Q`` at ``(beta, g)`` from all 2^16 states of the 4 x 4 torus."""
    lat, _, bonds2 = square_nnn(L)
    n = lat.n_sites
    states = np.arange(1 << n, dtype=np.int64)
    spins = 2 * ((states[:, None] >> np.arange(n)) & 1) - 1
    a = np.sum(spins[:, lat.bonds[:, 0]] * spins[:, lat.bonds[:, 1]], axis=1)
    b = np.sum(spins[:, bonds2[:, 0]] * spins[:, bonds2[:, 1]], axis=1)
    log_w = -beta * (-a + g * b)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    q = (b - s * a) / n
    m = w @ q
    qc = q - m
    return m, 1 - (w @ qc**4) / (3 * (w @ qc**2) ** 2)


def test_g_reweighting_matches_4x4_enumeration():
    beta, g0, s = 0.6, 0.56, 0.3
    sim = Simulation(J1J2(4, g0), beta, "heatbath", seed=11)
    sim.thermalize(1000)
    ts = sim.run(100_000)
    se = fm.SizeEnsembles(
        [ts["A"]], [ts["B"]], [beta], g=g0, J1=-1.0, n_sites=16, opts=fm.Options(blocks=32)
    )
    for g1 in (g0 - 0.03, g0 + 0.04):
        res = se.at_point(1.0 / beta, s, g1)
        mean, u = exact_q_moments(beta, g1, s)
        assert abs(res["U_Q"] - u) < 4.5 * res["dU_Q"], (g1, res["U_Q"], res["dU_Q"], u)
        # mean_Q is <Q> itself (the reference means are added back)
        assert abs(res["mean_Q"] - mean) < 4.5 * res["dmean_Q"], (g1, res["mean_Q"], mean)
        assert 0.5 < res["ess_fraction"] <= 1.0
    # no shift: the weights are uniform and nothing is lost
    assert se.at_point(1.0 / beta, s, g0)["ess_fraction"] == pytest.approx(1.0)


def test_group_pairs_and_mbar_weights_per_pair():
    a = np.array([4, 0, 4, 4, 0, 8])
    b = np.array([0, 4, 0, 4, 4, 0])
    inverse, a_u, b_u = fm.group_pairs(a, b)
    np.testing.assert_array_equal(a_u[inverse], a)
    np.testing.assert_array_equal(b_u[inverse], b)
    assert len(a_u) == 4
    # two chains at different beta: per-pair weights reproduce the per-sample MBAR weights
    rng = np.random.default_rng(1)
    a_runs = [4 * rng.integers(-8, 8, 400), 4 * rng.integers(-8, 8, 300)]
    b_runs = [4 * rng.integers(-8, 8, 400), 4 * rng.integers(-8, 8, 300)]
    se = fm.SizeEnsembles(
        a_runs, b_runs, [0.5, 0.55], g=0.6, J1=-1.0, n_sites=16, inefficiency=[1.0, 2.5]
    )
    mh = se.mbar(None)
    ens = se.ensemble(mh, None, 0.52)
    w = mh.weights(0.52)
    g1 = 0.63
    w1 = w * np.exp(-0.52 * (g1 - 0.6) * np.concatenate(b_runs))
    w1 /= w1.sum()
    q = (np.concatenate(b_runs) - 0.2 * np.concatenate(a_runs)) / 16
    assert ens.point(0.2, g1)["mean_Q"] == pytest.approx(w1 @ q, rel=1e-10)
    assert ens.ess(g1) == pytest.approx(w1.sum() ** 2 / (w1 @ w1), rel=1e-10)


def test_smoke_run_directory(tmp_path, capsys):
    assert fm.main(["--quick"]) == 0  # run_all.py compatibility: nothing to do
    assert "Nothing to do" in capsys.readouterr().out
    assert e13.main(["run", str(SMOKE), "--out", str(tmp_path), "--workers", "1"]) == 0
    run_dir = tmp_path / "smoke"
    before = {p.name: p.read_bytes() for p in (run_dir / "chains").iterdir()}
    args = ["--out", str(tmp_path), "--blocks", "4", "--s-grid", "21"]
    assert fm.main([str(SMOKE), *args]) == 0
    assert {p.name: p.read_bytes() for p in (run_dir / "chains").iterdir()} == before
    assert not (run_dir / "analysis.json").exists()  # e13's own outputs are not written
    res = json.loads((run_dir / "fieldmix.json").read_text())
    assert set(res) == {"meta", "chains", "results"}
    for key in ("paper", "definitions", "blocks", "bin_frac", "s_range", "g_window", "ess_min"):
        assert key in res["meta"]
    assert [(r["g"], r["L"], r["T"]) for r in res["results"]] == [
        (0.62, L, T) for L in (4, 8) for T in (0.95, 1.05, 1.15)
    ]
    for r in res["results"]:
        assert not r["partial"] and not r["T_outside_runs"]
        for name, keys in (("mixed", fm.MIX_KEYS), ("s0", fm.S0_KEYS)):
            block = r[name]
            assert isinstance(block["flags"], list)
            for k in keys:
                assert k in block and "d" + k in block
            if block["g_c"] is not None:
                for k in ("g_c_minus_g", "ess", "ess_over_n", "replicate_failures", "full"):
                    assert k in block
        assert set(r["D_curve"]) == {"s", "g_c", "D"} and len(r["D_curve"]["s"]) == 21
        h = r["histogram"]
        if r["mixed"]["g_c"] is None:
            assert h is None
        else:
            assert len(h["Q"]) == len(h["P"]) == len(h["dP"])
            assert h["Q"][0] == pytest.approx(-h["Q"][-1])
    assert any(r["mixed"]["g_c"] is not None for r in res["results"])
    table = (run_dir / "fieldmix.md").read_text()
    assert table.count("\n| 0.62 |") == 6 and "Our operational definition" in table
    assert (run_dir / "e13_smoke_fieldmix_g0.62_T1.05.png").stat().st_size > 0
    # explicit analysis temperatures; outside the runs they are flagged
    args = [*args, "--T", "1.05", "1.3", "--no-plots"]
    assert fm.main([str(run_dir), *args]) == 0
    res = json.loads((run_dir / "fieldmix.json").read_text())
    assert [r["T"] for r in res["results"]] == [1.05, 1.3, 1.05, 1.3]
    assert [r["T_outside_runs"] for r in res["results"]] == [False, True, False, True]
