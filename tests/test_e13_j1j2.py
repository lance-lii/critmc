"""experiments/e13_j1j2.py: checkpointed J1-J2 campaign runs and their first-order analysis."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from critmc import J1J2, Simulation
from critmc.io import load_npz
from critmc.rng import make_rng
from critmc.runner import StaleCacheError

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))  # the scripts import their helpers as `common`
e13 = importlib.import_module("e13_j1j2")

SMOKE = EXPERIMENTS / "e13_configs" / "smoke.json"
TASK = {"g": 0.62, "L": 4, "T": [1.0, 1.1], "therm": 20, "sweeps": 600, "every": 2}


def write_config(tmp_path, tasks=None, **top):
    cfg = {"name": "t", "seed": 7, "updates": "heatbath", "tasks": tasks or [TASK], **top}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path


def run(config, out, *extra) -> int:
    return e13.main(["run", str(config), "--out", str(out), "--workers", "1", *extra])


def analyze(config, out, *extra) -> int:
    return e13.main(["analyze", str(config), "--out", str(out), *extra])


def chain_files(run_dir: Path) -> dict:
    return {p.name: load_npz(p) for p in sorted((run_dir / "chains").glob("*.npz"))}


def assert_same_chains(dir_a: Path, dir_b: Path) -> None:
    a, b = chain_files(dir_a), chain_files(dir_b)
    assert sorted(a) == sorted(b) and a
    for name in a:
        (arr_a, meta_a), (arr_b, meta_b) = a[name], b[name]
        for key in ("A", "B", "Mx", "My", "spins"):
            np.testing.assert_array_equal(arr_a[key], arr_b[key], err_msg=f"{name}: {key}")
        assert meta_a["rng"] == meta_b["rng"] and meta_a["running"] == meta_b["running"]
        assert meta_a["progress"]["meas"] == meta_b["progress"]["meas"]


def finite(x) -> bool:
    return bool(np.all(np.isfinite(np.asarray(x, dtype=float))))


# -- run + analyze ---------------------------------------------------------------------
def test_smoke_run_and_analysis(tmp_path):
    assert run(SMOKE, tmp_path) == 0
    run_dir = tmp_path / "smoke"
    status = json.loads((run_dir / "status.json").read_text())
    assert status["fraction_done"] == 1.0
    assert {r["state"] for r in status["chains"].values()} == {"done"}
    assert json.loads((run_dir / "config.json").read_text()) == e13.load_config(SMOKE)
    arrays, meta = load_npz(run_dir / "chains" / "g0.62_L8_T1.05.npz")
    assert arrays["A"].dtype == np.int16 and len(arrays["A"]) == 2000 and meta["complete"]

    assert analyze(SMOKE, tmp_path) == 0  # with figures
    res = json.loads((run_dir / "analysis.json").read_text())
    assert set(res) == {"meta", "chains", "sizes", "crossings"}
    assert all(c["status"] == "complete" and c["used"] for c in res["chains"])
    for c in res["chains"]:
        assert finite([c[k] for k in ("tau_E", "tau_m2", "n_eff_E", "n_eff_m2", "inefficiency")])
        assert isinstance(c["low_n_eff"], bool)
    assert [(s["g"], s["L"]) for s in res["sizes"]] == [(0.62, 4), (0.62, 8)]
    for s in res["sizes"]:
        assert not s["partial"]
        lo, hi = s["window_T"]
        assert 0 < lo < hi
        assert finite([s["curves"][k] for k in ("T", "U", "dU", "V", "dV", "C", "dC")])
        cp, vm = s["C_peak"], s["V_min"]
        assert finite([cp["T"], cp["dT"], cp["C"], cp["dC"], vm["T"], vm["V"], vm["dV"]])
        assert lo - 1e-9 <= cp["T"] <= hi + 1e-9 and lo - 1e-9 <= vm["T"] <= hi + 1e-9
        assert vm["two_thirds_minus_V"] == pytest.approx(2 / 3 - vm["V"])
        h = s["histogram"]
        for key in ("bimodal", "T", "e_minus", "e_plus", "delta_e", "delta_F", "delta_F_over_L"):
            assert key in h
        assert h["bin_width_E"] == 16.0 and finite(h["P_C_peak"]["P"])
    (cr,) = res["crossings"]
    assert (cr["L1"], cr["L2"]) == (4, 8) and finite([cr["T"], cr["dT"], cr["U"], cr["dU"]])
    assert (run_dir / "summary.md").read_text().count("|") > 20
    assert (run_dir / "e13_smoke_g0.62.png").stat().st_size > 0


def test_parallel_run_equals_serial_run(tmp_path):
    config = write_config(tmp_path)
    assert run(config, tmp_path / "serial") == 0
    assert e13.main(["run", str(config), "--out", str(tmp_path / "par"), "--workers", "2"]) == 0
    assert_same_chains(tmp_path / "serial" / "t", tmp_path / "par" / "t")


# -- checkpoints -----------------------------------------------------------------------
def test_interrupted_run_resumes_bit_identically(tmp_path):
    config = write_config(tmp_path)
    assert run(config, tmp_path / "whole") == 0
    part_dir = tmp_path / "parts" / "t"
    # pause after every chunk, with chunk lengths that do not divide the chain: two chunks
    # of thermalisation (3 + 7 measurement steps), then 125 + 37 + 125 + 13 measurements
    for i, chunk in enumerate([6, 100, 250, 74, 250, 250]):
        if i == 3:  # a run killed while writing leaves a partial file behind
            (part_dir / "chains" / "g0.62_L4_T1.npz").rename(part_dir / "chains" / "keep.npz")
            (part_dir / "chains" / "g0.62_L4_T1.part.npz").write_bytes(b"truncated")
            (part_dir / "chains" / "keep.npz").rename(part_dir / "chains" / "g0.62_L4_T1.npz")
        args = ["--chunk-sweeps", str(chunk), "--max-chunks", "1"]
        assert run(config, tmp_path / "parts", *args) == 0
        if i == 2:  # partial data: analysed and marked as such
            assert analyze(config, tmp_path / "parts", "--no-plots", "--blocks", "4") == 0
            res = json.loads((part_dir / "analysis.json").read_text())
            assert {c["status"] for c in res["chains"]} == {"partial"}
            assert res["sizes"][0]["partial"] and finite(res["sizes"][0]["C_peak"]["C"])
            # jackknife ensembles rebuilt on every pass give the numbers of cached ones
            args = ["--no-plots", "--blocks", "4", "--cache-gb", "0"]
            assert analyze(config, tmp_path / "parts", *args) == 0
            lazy = json.loads((part_dir / "analysis.json").read_text())
            assert lazy["sizes"][0]["lazy_replicates"] and not res["sizes"][0]["lazy_replicates"]
            for key in ("curves", "C_peak", "V_min", "histogram"):
                assert lazy["sizes"][0][key] == res["sizes"][0][key]
    status = json.loads((part_dir / "status.json").read_text())
    assert {r["state"] for r in status["chains"].values()} == {"done"}
    assert not list(part_dir.glob("chains/*.part.npz"))
    assert_same_chains(tmp_path / "whole" / "t", part_dir)

    # every chain is reproducible on its own from (seed, g index, L, T index)
    arrays, _ = load_npz(part_dir / "chains" / "g0.62_L4_T1.1.npz")
    sim = Simulation(J1J2(4, 0.62), 1 / 1.1, "2*heatbath", seed=make_rng(7, 0, 4, 1))
    sim.thermalize(10, tune=False)
    ts = sim.run(300)
    for key in ("A", "B", "Mx", "My"):
        np.testing.assert_array_equal(ts[key], arrays[key])


def test_foreign_chain_files_are_refused(tmp_path, capsys):
    assert run(write_config(tmp_path), tmp_path) == 0
    chains = tmp_path / "t" / "chains"
    before = {p.name: p.read_bytes() for p in chains.iterdir()}
    changes = [
        (dict(seed=8), "seed"),
        (dict(updates="metropolis-random"), "updates"),
        (dict(tasks=[{**TASK, "every": 4}]), "every"),
        (dict(tasks=[{**TASK, "therm": 40}]), "therm"),
        (dict(tasks=[{**TASK, "T": [1.1, 1.0]}]), "keys"),  # inserted T: other stream
        (dict(tasks=[{**TASK, "g": 0.6}, TASK]), "keys"),  # inserted g: other stream
    ]
    for change, field in changes:
        bad = write_config(tmp_path, **change)
        assert run(bad, tmp_path) == 2, change
        err = capsys.readouterr().err
        assert "belongs to a different chain" in err and field in err, err
        assert analyze(bad, tmp_path, "--no-plots") == 2
        assert "belongs to a different chain" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in chains.iterdir()} == before
    with pytest.raises(StaleCacheError, match="seed"):
        args = e13.build_parser().parse_args(["run", str(write_config(tmp_path, seed=8))])
        args.out = str(tmp_path)
        e13.cmd_run(args)
    # a longer target extends the chains; appended g values and tasks get new streams
    longer = write_config(tmp_path, tasks=[{**TASK, "sweeps": 800}, {**TASK, "L": 6}])
    assert run(longer, tmp_path) == 0
    arrays, meta = load_npz(chains / "g0.62_L4_T1.npz")
    assert len(arrays["A"]) == 400 and meta["complete"]


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(tasks=[{**TASK, "sweeps": 601}]), "multiple of every"),
        (dict(tasks=[TASK, {**TASK, "T": [0.9]}]), "appears in two tasks"),
        (dict(tasks=[{**TASK, "L": 5}]), "even L"),
        (dict(tasks=[{**TASK, "g": 0.0}], updates="metropolis"), "not ergodic"),
        (dict(tasks=[{**TASK, "T": [1.0, 1.0]}]), "repeated"),
        (dict(tasks=[{**TASK, "sweep": 10}]), "unknown keys"),
        (dict(sweep=10), "unknown config keys"),
        (dict(name="a/b"), "plain file"),
        (dict(seed=None), "seed"),
        (dict(start="sideways"), "unknown start"),
    ],
)
def test_invalid_configs_are_refused(change, message):
    cfg = {"name": "t", "seed": 7, "tasks": [TASK], **change}
    with pytest.raises(e13.ConfigError, match=message):
        e13.normalize_config(cfg)


def test_schedule_and_run_all_compatibility(capsys):
    assert e13.measurement_schedule("heatbath", 4) == "4*heatbath"
    assert e13.measurement_schedule("2*metropolis-random", 3) == "6*metropolis-random"
    assert e13.measurement_schedule("heatbath+metropolis-random", 2) == (
        "heatbath+metropolis-random+heatbath+metropolis-random"
    )
    # run_all.py calls every experiment with options only
    assert e13.main([]) == 0 and e13.main(["--quick", "--workers", "3", "--no-plots"]) == 0
    assert "Nothing to do" in capsys.readouterr().out


# -- energy histogram ----------------------------------------------------------------------
def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


@pytest.mark.parametrize("bins_per_sigma", [10, 20])
def test_equal_height_and_barrier_of_two_gaussians(bins_per_sigma):
    """P(E) ~ a1 N(mu1, s) + a2 N(mu2, s) reweighted by exp(-beta E): known answers.

    At equal amplitudes the mixture is symmetric, with
    Delta F = D^2/8 - ln 2 + ln(1 + exp(-D^2/2)) for a separation of D widths.  Binning
    biases Delta F low by (w^2/24) [(ln P)'' at the valley (8/s^2 for D = 6) - (ln P)''
    at a peak (-1/s^2)], about 0.4 / bins_per_sigma^2.
    """
    mu1, mu2, a1, a2 = -1.1, -0.9, 0.7, 0.3
    d = 6.0  # peak separation in widths
    s = (mu2 - mu1) / d
    width = s / bins_per_sigma
    h = width / 20  # fine energy levels, 20 per bin and none on a bin edge
    x = np.arange(mu1 - 10 * s, mu2 + 10 * s, h) + 0.37 * h
    base = a1 * gaussian(x, mu1, s) + a2 * gaussian(x, mu2, s)
    bins = e13.EnergyBins(width, n_sites=1)
    idx = bins.index(x)

    def density_at(beta):
        return bins.density(idx, base * np.exp(-beta * (x - x.mean())))

    split = e13.detect_split(*density_at(0.0), smooth_bins=1.0)
    assert mu1 + 2 * s < split < mu2 - s
    beta = e13.equal_height_beta(density_at, split, (-20.0, 20.0))
    exact_beta = np.log(a2 / a1) / (mu2 - mu1)  # equal amplitudes of both Gaussians
    assert beta == pytest.approx(exact_beta, rel=1e-4)
    dp = e13.double_peak(*density_at(beta), split)
    shift = -exact_beta * s * s  # each Gaussian moves by -beta sigma^2
    assert dp["e_minus"] == pytest.approx(mu1 + shift, abs=0.01 * s)
    assert dp["e_plus"] == pytest.approx(mu2 + shift, abs=0.01 * s)
    assert dp["e_min"] == pytest.approx(0.5 * (mu1 + mu2) + shift, abs=0.01 * s)
    summary = e13._peak_summary(dp, L=10)
    barrier = d * d / 8 - np.log(2) + np.log1p(np.exp(-d * d / 2))
    bias = (9.0 / 24.0) / bins_per_sigma**2
    assert summary["delta_F"] == pytest.approx(barrier - bias, abs=0.15 * bias)
    assert summary["delta_F_over_L"] == pytest.approx(summary["delta_F"] / 10)
    assert summary["delta_e"] == pytest.approx(mu2 - mu1, abs=0.02 * s)
    # one Gaussian is not bimodal
    one = bins.density(idx, gaussian(x, mu1, s))
    assert e13.detect_split(*one, smooth_bins=1.0) is None


def test_energy_bins_hold_equal_numbers_of_levels():
    """Bins of k quanta 4|J1| hold the same number of attainable energies 4(-a + g b)."""
    n_sites = 64
    a, b = np.meshgrid(np.arange(-200, 201), np.arange(-60, 61))
    energy = (-1.0 * (4 * a) + 0.62 * (4 * b)).ravel()  # J1 A + J2 B, g = 0.62
    bins = e13.EnergyBins(4 * 4.0, n_sites)
    k, lo = bins.index(energy)
    counts = np.bincount(k)
    inner = counts[len(counts) // 4 : 3 * len(counts) // 4]  # away from the ragged ends
    assert inner.min() == inner.max() > 0
    centres, p = bins.density((k, lo), np.ones(len(energy)))
    assert np.allclose(np.diff(centres), 16.0 / n_sites)
    assert p.sum() * 16.0 / n_sites == pytest.approx(1)


def test_histogram_analysis_through_reweighting_and_jackknife():
    """A bimodal energy series at one beta: equal height, barrier and errors end to end."""
    rng = np.random.default_rng(3)
    n_sites, beta0, a1, d = 1024, 1.0, 0.7, 4.0
    mu1, mu2 = -1.1 * n_sites, -0.9 * n_sites
    s = (mu2 - mu1) / d
    n = 200_000
    energy = np.where(rng.random(n) < a1, rng.normal(mu1, s, n), rng.normal(mu2, s, n))
    data = e13.J1J2Data(
        L=32,
        n_sites=n_sites,
        betas=np.array([beta0]),
        energy=[energy],
        absm=[],
        m2=[rng.random(n)],
        m4=[],
        n_blocks=32,
    )
    # the default 4 quanta: 16 in E, s / 16 = 3.2 bins per peak width.  Over 12 seeds the
    # pulls of beta_eq and Delta F had rms 1.2 and 1.4 (arg-max statistics), hence 4 sigma
    # (n_blocks=32 as in the analysis)
    rec = e13.histogram_analysis(data, e13.EnergyBins(16.0, n_sites), (0.98, 1.02), beta0)
    assert rec["bimodal"] and rec["T_source"] == "equal_height"
    assert rec["replicate_failures"] == 0
    assert rec["bins_per_sigma"] == pytest.approx(0.95 * s / 16.0, rel=0.03)  # tails cut at 2 s
    exact_beta = beta0 + np.log((1 - a1) / a1) / (mu2 - mu1)
    d_beta = rec["dT"] / rec["T"] ** 2
    assert 1 / rec["T"] == pytest.approx(exact_beta, abs=4 * d_beta)
    shift = -(exact_beta - beta0) * s * s / n_sites
    assert rec["e_minus"] == pytest.approx(mu1 / n_sites + shift, abs=4 * rec["de_minus"])
    assert rec["e_plus"] == pytest.approx(mu2 / n_sites + shift, abs=4 * rec["de_plus"])
    # exact barrier minus the binning bias (w^2 / 24) (3 + 1) / s^2 for d = 4
    barrier = d * d / 8 - np.log(2) + np.log1p(np.exp(-d * d / 2)) - (16.0 / s) ** 2 / 6
    assert rec["delta_F"] == pytest.approx(barrier, abs=4 * rec["ddelta_F"])
    assert rec["delta_F_over_L"] == pytest.approx(rec["delta_F"] / 32)
    for key in ("dT", "de_minus", "de_plus", "ddelta_e", "ddelta_F"):
        assert 0 < rec[key] < 0.2, key
    assert rec["P_equal_height"]["T"] == pytest.approx(rec["T"], rel=1e-3)
