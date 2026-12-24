import numpy as np
import pytest

from critmc import Ising, square
from critmc.runner import StaleCacheError, Task, run_task, run_tasks

MODEL = {"model": "ising", "lattice": "square", "L": 8}


def make_task(beta=0.3, n_meas=200, seed=1, **kw):
    return Task(MODEL, beta, "metropolis", n_therm=50, n_meas=n_meas, seed=seed, name="run", **kw)


def test_task_is_reproducible_from_its_seed_and_keys():
    a = run_task(make_task(keys=("x", 3)))
    b = run_task(make_task(keys=("x", 3)))
    c = run_task(make_task(keys=("x", 4)))
    np.testing.assert_array_equal(a["E"], b["E"])
    assert not np.array_equal(a["E"], c["E"])


def test_cached_result_is_reused(tmp_path):
    first = run_tasks([make_task()], workers=1, out_dir=tmp_path, progress=False)[0]
    path = tmp_path / "run.npz"
    stamp = path.stat().st_mtime_ns
    again = run_tasks([make_task()], workers=1, out_dir=tmp_path, progress=False)[0]
    assert path.stat().st_mtime_ns == stamp  # not rewritten
    np.testing.assert_array_equal(first["E"], again["E"])


@pytest.mark.parametrize(
    "changed, field",
    [
        (dict(beta=0.6), "beta"),
        (dict(n_meas=400), "n_meas"),
        (dict(seed=2), "seed"),
        (dict(keys=("other",)), "keys"),
    ],
)
def test_cache_from_a_different_task_is_refused(tmp_path, changed, field):
    run_tasks([make_task()], workers=1, out_dir=tmp_path, progress=False)
    with pytest.raises(StaleCacheError, match=field):
        run_tasks([make_task(**changed)], workers=1, out_dir=tmp_path, progress=False)


def test_cache_without_a_task_record_is_refused(tmp_path):
    ts = run_task(make_task())
    del ts.meta["task"]
    ts.save(tmp_path / "run.npz")
    with pytest.raises(StaleCacheError, match="does not record"):
        run_tasks([make_task()], workers=1, out_dir=tmp_path, progress=False)


def test_rectangular_models_run_and_resume(tmp_path):
    # no name and no keys: the shape has to tell the two files apart
    tasks = [
        Task(Ising(square(4, m)).spec(), 0.3, "heatbath", n_therm=20, n_meas=100, seed=1)
        for m in (8, 6)
    ]
    first = run_tasks(tasks, workers=1, out_dir=tmp_path, progress=False)
    assert [r.n_sites for r in first] == [32, 24]
    stamps = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert len(stamps) == 2
    again = run_tasks(tasks, workers=1, out_dir=tmp_path, progress=False)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == stamps  # not rewritten
    for a, b in zip(first, again):
        assert a.meta == b.meta
        np.testing.assert_array_equal(a["E"], b["E"])


def test_default_file_name_of_a_lattice_with_equal_extents():
    task = Task(MODEL, 0.3, "heatbath", n_therm=20, n_meas=100, seed=1)
    assert task.filename == "ising_L8_b0.30000000_run.npz"


def test_results_come_back_in_task_order(tmp_path):
    tasks = [
        Task(MODEL, b, "metropolis", n_therm=20, n_meas=50, seed=1, keys=(k,), name=f"r{k}")
        for k, b in enumerate((0.2, 0.4, 0.6))
    ]
    runs = run_tasks(tasks, workers=2, out_dir=tmp_path, progress=False)
    assert [r.beta for r in runs] == [0.2, 0.4, 0.6]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r0.npz", "r1.npz", "r2.npz"]


@pytest.mark.parametrize("workers", [1, 2])
def test_tasks_that_share_a_result_file_are_refused(tmp_path, workers):
    tasks = [Task(MODEL, 0.3, "metropolis", n_therm=20, n_meas=50, seed=s) for s in (1, 2)]
    with pytest.raises(ValueError, match="share a result file: ising_L8_b0.30000000_run.npz"):
        run_tasks(tasks, workers=workers, out_dir=tmp_path, progress=False)
    assert not list(tmp_path.iterdir())  # refused before anything was run
    runs = run_tasks(tasks, workers=workers, progress=False)  # no files, nothing to share
    assert [r.meta["task"]["seed"] for r in runs] == [1, 2]


def test_file_names_that_differ_only_in_case_are_refused(tmp_path):
    # they are one file where the file system ignores case, as on macOS and Windows
    tasks = [
        Task(MODEL, 0.3, "metropolis", n_therm=20, n_meas=50, seed=s, name=name)
        for s, name in enumerate(("A", "b", "a"))
    ]
    with pytest.raises(ValueError, match=r"share a result file: A\.npz, a\.npz\."):
        run_tasks(tasks, workers=1, out_dir=tmp_path, progress=False)
    assert not list(tmp_path.iterdir())
