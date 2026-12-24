"""experiments/e05_wang_landau.py: errors at checkpoints and the late slope."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from critmc import Ising, square
from critmc.exact import dos
from critmc.flathist import WangLandau

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))  # the scripts import their helpers as `common`
e05 = importlib.import_module("e05_wang_landau")


def test_late_slope_leaves_out_the_time_after_the_first_stop():
    t = np.geomspace(1e5, 1e10, 36)
    stop = 6e8
    err = np.minimum(t, stop) ** -0.5  # constant once the run has ended
    slope, points = e05.late_slope(t, err, 1e8, [2e9, stop, 9e8])
    assert slope == pytest.approx(-0.5)
    assert points == np.count_nonzero((t >= 1e8) & (t <= stop))


def test_levels_missing_at_a_checkpoint_count_as_a_flat_guess():
    exact = dos.ising_dos(8).log_g
    possible = np.isfinite(exact)
    res = WangLandau(Ising(square(8)), seed=1).run(1e-3, checkpoints=[1000])
    ((t, _, mean, worst, found),) = e05.checkpoint_errors(res, exact)
    ln_g = res.checkpoints[0][2]
    seen = ln_g > 0
    assert t == 1000 and found == seen.sum() < res.visited.sum()
    # normalise over the levels seen so far; a flat guess is ln g = 0
    est = np.zeros_like(exact)
    est[seen] = ln_g[seen] - np.logaddexp.reduce(ln_g[seen]) + 64 * np.log(2)
    err = np.abs(est - exact)[possible]
    assert mean == pytest.approx(err.mean()) and worst == pytest.approx(err.max())
