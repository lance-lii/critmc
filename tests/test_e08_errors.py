"""experiments/e08_ising3d_fss.py: the exponent errors include the error of beta_c."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq, curve_fit

from critmc.fss import SizeData
from critmc.reweight import canonical_observables
from critmc.runner import Task, run_task

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))  # the scripts import their helpers as `common`
e08 = importlib.import_module("e08_ising3d_fss")

SIZES = (4, 6, 8, 12, 16)
PAIRS = ((4, 8), (6, 12), (8, 16))
BLOCKS = 16


@pytest.fixture(scope="module")
def runs():
    """One short Wolff run per size at the simulation coupling of E08."""
    return {
        L: run_task(
            Task(
                {"model": "ising", "lattice": "cubic", "L": L},
                e08.B0,
                "wolff",
                n_therm=500,
                n_meas=20_000,
                seed=5,
                keys=("e08-errors", L),
            )
        )
        for L in SIZES
    }


@pytest.fixture(scope="module")
def data(runs):
    return {L: SizeData.from_runs([r], n_blocks=BLOCKS) for L, r in runs.items()}


@pytest.fixture(scope="module")
def result(data):
    return e08.analyse(data)


def brute_force_errors(runs, result):
    """Delete one block of one size and redo everything from the raw series.

    Only the weights of the fits are taken from ``result``.  With one run per size
    the reweighting is a single histogram, so nothing is shared with SizeData.
    """
    raw = {L: np.array([r["E"], r["absm"], r["m2"], r["m4"]], dtype=float) for L, r in runs.items()}

    def obs(x, L, beta):
        return canonical_observables(*x[L], e08.B0, beta, L**3)

    def chain(x):
        bs, us = [], []
        for L1, L2 in PAIRS:
            b = brentq(lambda t: obs(x, L1, t)["U"] - obs(x, L2, t)["U"], 0.217, 0.227)  # noqa: B023
            bs.append(b)
            us.append(obs(x, L1, b)["U"])
        lc = np.array([p[0] for p in PAIRS], dtype=float)
        out = []
        for v, power, name in ((bs, 1.587 + 0.83, "beta"), (us, 0.83, "U")):
            w = 1 / np.array([c[name][1] for c in result["crossings"]])
            design = np.stack([np.ones(3), lc**-power], axis=1)
            out.append(np.linalg.lstsq(design * w[:, None], np.array(v) * w, rcond=None)[0][0])
        at = [obs(x, L, out[0]) for L in SIZES]
        for key in ("chi0", "absm"):
            y = np.array([o[key] for o in at])
            dy = np.array([result["at"][L][key].error for L in SIZES])
            for first, model, p0 in (
                (1, lambda L, a, e: a * L**e, (1, 0)),
                (0, lambda L, a, e, c: a * L**e * (1 + c * L**-0.83), (1, 0, 0)),
            ):
                L = np.array(SIZES[first:], dtype=float)
                p, _ = curve_fit(model, L, y[first:], p0, dy[first:], maxfev=20000)
                out.append(p[1])
        return out

    var = 0.0
    for L in SIZES:
        blocks = np.array_split(np.arange(raw[L].shape[1]), BLOCKS)
        reps = [chain({**raw, L: np.delete(raw[L], i, axis=1)}) for i in blocks]
        var = var + (BLOCKS - 1) * np.var(reps, axis=0)
    return np.sqrt(var)


def quoted_errors(result):
    fits = [result["fits"][k][kind][1] for k in ("chi0", "absm") for kind in ("plain", "corrected")]
    return np.array([result["beta_c"].error, result["U_star"].error, *fits])


def test_errors_match_brute_force_jackknife_of_the_whole_chain(runs, result):
    np.testing.assert_allclose(quoted_errors(result), brute_force_errors(runs, result), rtol=0.01)


def test_errors_with_beta_c_held_fixed_are_the_fit_errors(data, result, monkeypatch):
    # without the shift of beta_c only the independent errors of the sizes are left,
    # which the covariance matrix of the fit already contains
    monkeypatch.setattr(e08, "critical_point", lambda *_: (result["beta_c"], result["U_star"]))
    fixed = e08.analyse(data)
    assert fixed["beta_c"].error == pytest.approx(0, abs=1e-15)
    y = {k: np.abs([fixed["at"][L][k].value for L in SIZES]) for k in e08.EXPONENTS}
    dy = {k: np.array([fixed["at"][L][k].error for L in SIZES]) for k in e08.EXPONENTS}
    for key, (plain, corrected) in e08.exponent_fits(SIZES, y, dy).items():
        assert fixed["fits"][key]["plain"][1] == pytest.approx(plain["exponent"].error, rel=0.05)
        assert fixed["fits"][key]["corrected"][1] == pytest.approx(
            corrected["exponent"].error, rel=0.15
        )
    # and in this case the full error of the plain fits is much larger
    for key in ("chi0", "absm"):
        assert result["fits"][key]["plain"][1] > 1.5 * fixed["fits"][key]["plain"][1]


def test_central_values_are_the_bias_corrected_ones(data, result):
    y = np.array([result["at"][L]["chi0"].value for L in SIZES])
    dy = np.array([result["at"][L]["chi0"].error for L in SIZES])
    assert result["at"][16]["chi0"] == data[16].at(result["beta_c"].value, ["chi0"])["chi0"]
    assert result["fits"]["chi0"]["plain"][0] == pytest.approx(
        e08.fit_power_law(SIZES[1:], y[1:], dy[1:])["exponent"].value, rel=1e-9
    )


def test_quick_sizes_take_beta_c_from_the_largest_pair(data):
    """The --quick sizes: no extrapolation, so its error is that of the one crossing."""
    quick = e08.analyse({L: data[L] for L in (8, 12, 16)})
    (crossing,) = quick["crossings"]
    assert quick["beta_c"].value == crossing["beta"][0]
    assert quick["beta_c"].error == pytest.approx(crossing["beta"][1], rel=1e-6)
    assert quick["U_star"].error == pytest.approx(crossing["U"][1], rel=1e-6)
    for fits in quick["fits"].values():
        assert np.isfinite([fits["plain"][1], fits["corrected"][1]]).all()
