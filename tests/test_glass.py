import numpy as np
import pytest

from critmc import chain, cubic, square, triangular
from critmc.exact.enumeration import ea_energies
from critmc.glass import (
    DisorderAverage,
    EdwardsAnderson,
    ParallelTempering,
    feedback_temperatures,
    geometric_temperatures,
)
from critmc.kernels import glass as kg


@pytest.fixture(scope="module")
def small_sample():
    lat = square(4)
    ea = EdwardsAnderson(lat, seed=11)
    energies = ea_energies(lat, ea.couplings)
    n = lat.n_sites
    states = np.arange(1 << n)
    spins = (2 * ((states[:, None] >> np.arange(n)) & 1) - 1).astype(np.float64)
    return lat, ea, energies, spins


def test_neighbour_couplings_consistent(small_sample):
    lat, ea, energies, spins = small_sample
    s = spins[12345].astype(np.int8)
    e_bonds = ea.energy(s)
    e_sites = -0.5 * sum(
        ea.jn[i, k] * s[i] * s[lat.nbr[i, k]] for i in range(lat.n_sites) for k in range(lat.z)
    )
    assert e_bonds == pytest.approx(e_sites)
    assert e_bonds == pytest.approx(energies[12345])


def test_parallel_tempering_matches_enumeration(small_sample):
    lat, ea, energies, spins = small_sample
    temps = geometric_temperatures(0.4, 2.5, 8)
    run = ParallelTempering(ea, temps, seed=5).run(16)
    eq = run.equilibrium()
    n = lat.n_sites
    b = lat.bonds
    for k, T in enumerate(run.temperatures):
        w = np.exp(-(energies - energies.min()) / T)
        w /= w.sum()
        corr = (spins * w[:, None]).T @ spins
        assert eq["e"][k] == pytest.approx(w @ energies / n, abs=0.01)
        assert eq["q2"][k] == pytest.approx(np.sum(corr**2) / n**2, abs=0.01)
        assert eq["ql"][k] == pytest.approx(np.mean(corr[b[:, 0], b[:, 1]] ** 2), abs=0.01)
    assert np.all(run.swap_rate > 0.3)
    assert run.trips.sum() > 100


@pytest.mark.parametrize(
    "ea",
    [
        EdwardsAnderson(chain(8), np.ones(8)),
        EdwardsAnderson(chain(8), disorder="bimodal", seed=1),
        EdwardsAnderson(square(2, 3), disorder="bimodal", seed=0),
    ],
    ids=["ring, J = 1", "ring, J = +-1", "2 x 3 torus, J = +-1"],
)
def test_equal_couplings_are_sampled_ergodically(ea):
    """Regression: couplings of one magnitude gave energies that depended on the seed.

    Every flip with dE = 0 was accepted, so in site order such flips were forced
    and the states split into separate classes.  Longer runs did not help: the
    ferromagnetic ring at T = 0.7 gave e = -0.68 or -0.48 instead of -0.957.
    """
    energies = ea_energies(ea.lattice, ea.couplings)
    for seed in range(3):
        run = ParallelTempering(ea, [2.0, 1.5, 1.0, 0.7], seed=seed).run(16)
        for T, e in zip(run.temperatures, run.equilibrium()["e"]):
            w = np.exp(-(energies - energies.min()) / T)
            assert e == pytest.approx(w @ energies / w.sum() / ea.n_sites, abs=0.02)


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("inf"), float("nan")])
def test_temperatures_must_be_finite_and_positive(bad):
    """Regression: these ran without an error.

    At T = inf every flip is accepted, so a sweep only maps s to -s: on
    cubic(4) three seeds gave e = -0.002, 0.039 and 0.336 (exact 0).
    """
    ea = EdwardsAnderson(cubic(4), seed=0)
    for temperatures in ([bad], [2.0, bad, 1.0]):
        with pytest.raises(ValueError, match="temperatures must be finite and positive"):
            ParallelTempering(ea, temperatures, seed=1)


def test_gaussian_identity_and_disorder_average():
    lat = cubic(4)
    temps = geometric_temperatures(0.8, 2.0, 8)
    runs = [
        ParallelTempering(EdwardsAnderson(lat, seed=s), temps, seed=100 + s).run(14)
        for s in range(20)
    ]
    avg = DisorderAverage(runs, L=4)
    eq = avg.equilibration()
    # in equilibrium the disorder averages of e and -(z/2)(1 - q_l)/T agree for Gaussian
    # couplings; single samples scatter, so compare within the sample-to-sample error
    z = (eq["e"][-1] - eq["e_from_ql"][-1]) / eq["residual_error"][-1]
    assert np.all(np.abs(z) < 4.0)
    assert avg.identity_residuals().shape == (14, 20, 8)
    obs = avg.observables(n_boot=50)
    g, dg = obs["g"]
    assert g[-1] > g[0]  # temperatures run hot -> cold; g grows towards low T
    assert np.all(dg >= 0)
    assert np.all(obs["xi_L"][0] >= 0)


@pytest.mark.parametrize(
    "lat, k_min",
    [
        (square(12), 2 * np.pi / 12),
        (cubic(6), 2 * np.pi / 6),
        (triangular(12), 4 * np.pi / (np.sqrt(3) * 12)),
    ],
    ids=["square", "cubic", "triangular"],
)
def test_correlation_length_uses_the_smallest_wave_vector_of_the_lattice(lat, k_min):
    # overlaps with chi(0) / chi(k) = 1 + xi^2 (2 sin(k/2))^2 and a known xi
    xi = np.array([3.0, 0.7])
    run = ParallelTempering(EdwardsAnderson(lat, seed=1), [2.0, 1.0], seed=2).run(1)
    run.acc[-1, :, kg.OBS_COUNT] = 1.0
    run.acc[-1, :, kg.OBS_Q2] = 0.5
    run.acc[-1, :, kg.OBS_QK2] = 0.5 / (1.0 + (xi * 2 * np.sin(k_min / 2)) ** 2)
    obs = DisorderAverage([run, run], L=lat.L).observables(n_boot=5)
    np.testing.assert_allclose(obs["xi_L"][0] * lat.L, xi, rtol=1e-12)


@pytest.mark.parametrize("lat", [square(4, 8), triangular(4, 6)], ids=repr)
def test_no_correlation_length_when_the_directions_differ(lat):
    # qk2 averages over directions with different |k_min|; everything else is well defined
    temps = [2.0, 1.4, 1.0]
    runs = [ParallelTempering(EdwardsAnderson(lat, seed=s), temps, seed=s).run(8) for s in range(4)]
    obs = DisorderAverage(runs, L=lat.L).observables(n_boot=10)
    xi, xi_error = obs.pop("xi_L")
    assert np.all(np.isnan(xi)) and np.all(np.isnan(xi_error))
    assert set(obs) == {"e", "ql", "g", "chi_sg"}
    for value, error in obs.values():
        assert np.all(np.isfinite(value)) and np.all(np.isfinite(error))


def test_feedback_temperatures_keep_endpoints():
    temps = np.linspace(0.5, 2.0, 6)
    hist = np.array([[10, 90], [30, 70], [50, 50], [60, 40], [80, 20], [95, 5]])
    new = feedback_temperatures(temps, hist)
    assert new[0] == pytest.approx(0.5) and new[-1] == pytest.approx(2.0)
    assert np.all(np.diff(new) > 0)


def _label_hist(f):
    """Histogram of replica labels with fraction ``f`` coming from the hottest temperature."""
    up = np.round(1e6 * np.asarray(f)).astype(np.int64)
    return np.column_stack([up, 1_000_000 - up])


def test_feedback_temperatures_leave_an_optimal_set_unchanged():
    # f falling by the same amount across every interval is the optimum of
    # Katzgraber et al., whatever the spacing of the temperatures
    temps = geometric_temperatures(0.5, 2.0, 9)
    new = feedback_temperatures(temps, _label_hist(np.linspace(0.0, 1.0, 9)))
    np.testing.assert_allclose(new, temps, rtol=1e-12)


def test_feedback_temperatures_move_towards_a_bottleneck():
    # replicas diffuse freely except across the interval [1.0, 1.25], where f jumps
    temps = np.linspace(0.5, 2.0, 7)
    f = np.array([0.0, 0.05, 0.1, 0.9, 0.95, 1.0, 1.0])
    new = feedback_temperatures(temps, _label_hist(f))
    inside = lambda t: int(np.sum((t > 1.0) & (t < 1.25)))  # noqa: E731
    assert inside(temps) == 0 and inside(new) >= 2
    assert np.all(np.diff(new) > 0)


def test_feedback_temperatures_accept_any_order():
    temps = geometric_temperatures(0.5, 2.0, 9)
    hist = _label_hist(np.linspace(0.0, 1.0, 9))
    np.testing.assert_allclose(
        feedback_temperatures(temps[::-1], hist[::-1]), feedback_temperatures(temps, hist)
    )
