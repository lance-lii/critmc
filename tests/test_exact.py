import mpmath as mp
import numpy as np
import pytest

from critmc.exact import chains, dos, enumeration, kaufman, onsager, potts, zeros
from critmc.lattice import hypercubic, square


@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (4, 4), (3, 4), (4, 3), (2, 6), (4, 5)])
def test_kaufman_matches_enumeration(shape):
    lat = hypercubic(shape)
    jd = enumeration.ising_joint_dos(lat)
    n = lat.n_sites
    for beta in (0.05, 0.3, onsager.BETA_C, 0.7, 1.5):
        th = kaufman.thermodynamics(beta, *shape)
        u = jd.average(beta, lambda e, m: e) / n
        e2 = jd.average(beta, lambda e, m: e * e)
        c = beta**2 * (e2 - (u * n) ** 2) / n
        assert th["lnZ"][0] == pytest.approx(jd.log_z(beta), abs=1e-11)
        assert th["u"][0] == pytest.approx(u, abs=1e-11)
        assert th["c"][0] == pytest.approx(c, abs=1e-10)


def test_kaufman_at_the_critical_point_is_finite():
    th = kaufman.thermodynamics(onsager.BETA_C, 64)
    assert np.all(np.isfinite([th["u"][0], th["c"][0], th["lnZ"][0]]))
    # finite-size specific heat at K_c grows like (8 K_c^2 / pi) ln L
    c1 = kaufman.specific_heat(onsager.BETA_C, 512)
    c2 = kaufman.specific_heat(onsager.BETA_C, 1024)
    assert (c2 - c1) / np.log(2) == pytest.approx(onsager.heat_capacity_amplitude(), rel=1e-3)


@pytest.mark.parametrize("T", [1.5, 2.0, 2.2, 2.4, 3.0, 5.0])
def test_kaufman_converges_to_onsager(T):
    beta = 1.0 / T
    th = kaufman.thermodynamics(beta, 400)
    assert th["u"][0] == pytest.approx(onsager.energy(T), abs=2e-9)
    if abs(T - onsager.T_C) > 0.1:
        assert th["c"][0] == pytest.approx(onsager.specific_heat(T), abs=1e-6)
    # below T_c the torus has a two-fold degenerate ground state: f_L = f - T ln2 / N
    shift = T * np.log(2) / 400**2 if T < onsager.T_C else 0.0
    assert th["f"][0] == pytest.approx(onsager.free_energy(T) - shift, abs=1e-9)


def test_onsager_thermodynamic_consistency():
    for T in (1.7, 2.1, 2.5, 3.5):
        b, h = 1.0 / T, 1e-5
        bf = lambda x: x * onsager.free_energy(1.0 / x)  # noqa: E731
        assert (bf(b + h) - bf(b - h)) / (2 * h) == pytest.approx(onsager.energy(T), abs=1e-7)
        du = (onsager.energy(1 / (b + h)) - onsager.energy(1 / (b - h))) / (2 * h)
        assert -(b**2) * du == pytest.approx(onsager.specific_heat(T), rel=1e-6)
    assert onsager.magnetization(2.0) == pytest.approx(0.9113, abs=1e-4)
    assert onsager.magnetization(2.5) == 0.0
    assert onsager.T_C == pytest.approx(2.269185314213022)


def _onsager_mp(T):
    """Energy and specific heat of Onsager's solution at the float ``T``, to 40 digits."""
    with mp.workdps(60):

        def u(k):
            t = mp.tanh(2 * k)
            a = 2 * t * t - 1
            return -(1 + 2 / mp.pi * a * mp.ellipk(1 - a * a)) / t

        k = 1 / mp.mpf(float(T))
        return float(u(k)), float(-(k**2) * mp.diff(u, k, h=mp.mpf(10) ** -25))


@pytest.mark.parametrize("dt", [1e-13, 1e-10, 1e-8, 1e-6, 1e-4])
def test_onsager_close_to_the_critical_point(dt):
    for T in (onsager.T_C - dt, onsager.T_C + dt):
        u, c = _onsager_mp(T)
        assert onsager.energy(T) == pytest.approx(u, abs=1e-14)
        # the log is as sharp as T - T_c is in double precision
        assert onsager.specific_heat(T) == pytest.approx(c, rel=1e-16 / dt + 1e-13)


def test_onsager_specific_heat_at_the_critical_point_is_not_nan():
    c = onsager.specific_heat(np.array([1.0, onsager.T_C, 5.0]))
    assert not np.isnan(c).any()
    assert c[1] > 15


def test_exact_dos_small_lattice_matches_enumeration():
    d = dos.ising_dos(4)
    jd = enumeration.ising_joint_dos(square(4))
    by_energy = dict(zip(jd.energies.astype(int), jd.counts.sum(axis=1)))
    for e, g in zip(d.energies.astype(int), d.g):
        assert g == by_energy.get(e, 0)


@pytest.mark.parametrize("L", [6, 8, 12])
def test_exact_dos_reproduces_kaufman(L):
    d = dos.ising_dos(L)
    assert sum(d.g) == 2 ** (L * L)
    betas = np.array([0.1, 0.35, onsager.BETA_C, 0.6])
    c = d.canonical(betas)
    th = kaufman.thermodynamics(betas, L)
    assert np.allclose(c["u"], th["u"], atol=1e-12)
    assert np.allclose(c["c"], th["c"], atol=1e-10)
    assert np.allclose(c["lnZ"], th["lnZ"], atol=1e-10)


@pytest.mark.parametrize("L", [8, 32])
@pytest.mark.parametrize("beta", [0.44, 1.0, 3.0, 5.0])
def test_exact_dos_specific_heat_at_low_temperature(L, beta):
    d = dos.ising_dos(L)
    with mp.workdps(50):
        w = [g * mp.exp(-4 * j * mp.mpf(beta)) for j, g in enumerate(d.g)]
        z = mp.fsum(w)
        mean = mp.fsum(4 * j * x for j, x in enumerate(w)) / z
        var = mp.fsum((4 * j - mean) ** 2 * x for j, x in enumerate(w)) / z
        ref = float(mp.mpf(beta) ** 2 * var / L**2)
    assert d.canonical(beta)["c"][0] == pytest.approx(ref, rel=1e-6)


def test_exact_dos_rectangular_and_cache(tmp_path):
    d = dos.ising_dos(4, 6, cache_dir=tmp_path)
    assert (tmp_path / "ising_dos_4x6.txt").exists()
    again = dos.ising_dos(4, 6, cache_dir=tmp_path)
    assert again.g == d.g
    lat = hypercubic((4, 6))
    jd = enumeration.ising_joint_dos(lat)
    assert d.log_z(0.3)[0] == pytest.approx(jd.log_z(0.3), abs=1e-12)
    for shape in ((5,), (4, 3), (0,), (-2,), (4, 0)):
        with pytest.raises(ValueError, match="even and at least 2"):
            dos.ising_dos(*shape)


@pytest.mark.parametrize("shape", [(2, 2), (2, 4), (4, 2), (2, 6), (6, 2), (2, 8)])
def test_exact_dos_of_a_torus_two_sites_wide(shape):
    """An extent of 2 doubles the bonds across it; the counts are still exact."""
    L, M = shape
    n = L * M
    spins = (((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2 - 1).reshape(-1, L, M)
    energy = -(spins * np.roll(spins, 1, 1)).sum((1, 2)) - (spins * np.roll(spins, 1, 2)).sum(
        (1, 2)
    )
    counted = np.bincount((energy + 2 * n) // 4, minlength=n + 1)
    d = dos.ising_dos(L, M)
    assert list(d.g) == counted.tolist()
    assert d.g[2] == dos._first_excited(L, M)
    assert d.log_z(0.3)[0] == pytest.approx(kaufman.log_partition(0.3, L, M), abs=1e-10)


def test_polynomial_value_matches_real_kaufman():
    with mp.workdps(30):
        L, beta = 6, 0.37
        p = dos.partition_polynomial_value(mp.exp(-4 * beta), L)
        ln_z = float(mp.log(p.real)) + 2 * L * L * beta
    assert ln_z == pytest.approx(kaufman.log_partition(beta, L), abs=1e-12)


def test_fisher_zeros_small_lattice():
    z = zeros.fisher_zeros(dos.ising_dos(4))
    assert len(z) == 2 * 16
    # zeros come in +- pairs and complex-conjugate pairs
    assert np.allclose(np.sort_complex(z), np.sort_complex(-z), atol=1e-8)
    assert np.allclose(np.sort_complex(z), np.sort_complex(np.conj(z)), atol=1e-8)


def test_leading_fisher_zeros_give_nu_equal_one():
    lz = zeros.leading_zeros([8, 16, 32, 64, 128])
    L = np.array([z.L for z in lz], dtype=float)
    d = np.array([z.distance for z in lz])
    slope = np.polyfit(np.log(L[-3:]), np.log(d[-3:]), 1)[0]
    assert -slope == pytest.approx(1.0, abs=2e-3)
    # the leading zero approaches u_c = sqrt(2) - 1 from the upper half plane
    assert all(z.u.imag > 0 for z in lz)
    assert lz[-1].distance < 6e-3


def test_leading_zeros_do_not_depend_on_the_sizes_asked_for():
    """Any set of sizes gives the zeros of the full doubling ladder."""
    ref = {z.L: z.u for z in zeros.leading_zeros([4, 8, 16, 32, 64])}
    for sizes in ([64], [4, 64], [32, 8], [16, 16, 64]):
        got = zeros.leading_zeros(sizes)
        assert [z.L for z in got] == sorted(set(sizes))
        for z in got:
            assert z.u == pytest.approx(ref[z.L], abs=1e-13)
    # a size off the doubling ladder, reached through 8, 16 or directly from 8, 12
    assert zeros.leading_zeros([24])[0].u == pytest.approx(
        zeros.leading_zeros([8, 12, 24])[-1].u, abs=1e-13
    )


def test_leading_zeros_ladder():
    assert zeros._ladder([64]) == [8, 16, 32, 64]
    assert zeros._ladder([4, 64]) == [4, 8, 16, 32, 64]
    assert zeros._ladder([6, 8, 12, 16, 24]) == [6, 8, 12, 16, 24]
    assert zeros._ladder([24, 100]) == [8, 16, 24, 48, 96, 100]


def test_leading_zeros_reject_sizes_they_cannot_solve():
    for sizes in ([5], [8, 9], [2], [0, 8]):
        with pytest.raises(ValueError, match="even and at least 4"):
            zeros.leading_zeros(sizes)
    assert zeros.leading_zeros([]) == []


def test_potts_exact_values():
    assert potts.beta_c(2) == pytest.approx(np.log(1 + np.sqrt(2)))
    assert potts.latent_heat(10) == pytest.approx(0.696049, abs=1e-6)
    assert potts.latent_heat(4) == 0.0
    eo, ed = potts.phase_energies(10)
    assert eo == pytest.approx(-1.664253, abs=1e-6)
    assert ed == pytest.approx(-0.968203, abs=1e-6)
    # the 2-state Potts model is the Ising model with K_Ising = K_Potts / 2
    assert potts.beta_c(2) / 2 == pytest.approx(onsager.BETA_C)


def test_potts_interface_tension_matches_published_correlation_lengths():
    # xi_d at beta_c, Buffenoir & Wallon (1993) as tabulated by Janke (hep-lat/9410021)
    for q, xi in [(7, 48.095907), (10, 10.559519), (15, 4.180954), (20, 2.695502)]:
        assert potts.disordered_correlation_length(q) == pytest.approx(xi, rel=1e-7)
        assert potts.interface_tension(q) == pytest.approx(1 / xi, rel=1e-7)
    with pytest.raises(ValueError, match="q > 4"):
        potts.interface_tension(4)


def test_on_chain_limits():
    from scipy.special import iv

    for b in (0.4, 1.0, 2.5):
        assert chains.on_ring_energy(b, 400, 2) == pytest.approx(-iv(1, b) / iv(0, b), rel=1e-10)
        langevin = 1 / np.tanh(b) - 1 / b
        assert chains.on_ring_energy(b, 400, 3) == pytest.approx(-langevin, rel=1e-10)
    # specific heat is the beta-derivative of the energy
    b, h = 0.9, 1e-5
    du = (chains.on_ring_energy(b + h, 6, 3) - chains.on_ring_energy(b - h, 6, 3)) / (2 * h)
    assert -(b**2) * du == pytest.approx(chains.on_ring_specific_heat(b, 6, 3), rel=1e-6)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("n_sites", [3, 4, 100])
def test_on_ring_at_small_beta(n, n_sites):
    """``u = -beta / n`` and ``c = beta^2 / n`` to leading order, exactly 0 at ``beta = 0``."""
    assert chains.on_ring_energy(0.0, n_sites, n) == 0.0
    assert chains.on_ring_specific_heat(0.0, n_sites, n) == 0.0
    for b in (1e-12, 1e-5, 1e-4, -1e-4):
        assert chains.on_ring_energy(b, n_sites, n) == pytest.approx(-b / n, rel=1e-3)
        assert chains.on_ring_specific_heat(b, n_sites, n) == pytest.approx(b * b / n, rel=1e-3)


def _on_ring_mp(beta, n_sites, n, dps=40):
    """Energy and specific heat from the same sums in ``dps`` digits with three times the
    orders they need."""
    with mp.workdps(dps):
        b = mp.mpf(abs(beta))
        sign = 1 if beta > 0 else -1
        shift = mp.mpf(n - 2) / 2
        top = 60 + int(30 * np.sqrt(abs(beta) / n_sites))
        # b^-shift I_{l+shift}(b), whose derivatives follow from I' = I_{+1} + (order / b) I
        bes = [mp.besseli(l + shift, b) * mp.exp(-b) for l in range(top + 3)]
        z = first = second = mp.mpf(0)
        for l in range(top):
            i0, i1, i2 = bes[l : l + 3]
            d1 = i1 + l * i0 / b
            d2 = i2 + (2 * l + 1) * i1 / b + l * (l - 1) * i0 / b**2
            # lambda_l(-b) = (-1)^l lambda_l(b)
            deg = (2 * l + 1 if n == 3 else (1 if l == 0 else 2)) * sign ** (l * n_sites)
            z += deg * i0**n_sites
            first += sign * deg * n_sites * i0 ** (n_sites - 1) * d1
            second += deg * n_sites * i0 ** (n_sites - 2) * ((n_sites - 1) * d1**2 + i0 * d2)
        u = float(-first / z / n_sites)
        c = float(b**2 * (second / z - (first / z) ** 2) / n_sites)
    return u, c


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("n_sites", [3, 4, 100])
@pytest.mark.parametrize("beta", [300.0, 800.0, 3000.0])
def test_on_ring_at_large_beta(n, n_sites, beta):
    u, c = _on_ring_mp(beta, n_sites, n)
    assert chains.on_ring_energy(beta, n_sites, n) == pytest.approx(u, abs=1e-14)
    # <E^2> - <E>^2 is of order N^2 and cancels to N / beta^2
    assert chains.on_ring_specific_heat(beta, n_sites, n) == pytest.approx(c, rel=1e-5)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("n_sites", [3, 4, 5, 7, 21, 100])
def test_on_ring_at_negative_beta_is_accurate_or_refused(n, n_sites):
    """The eigenvalue sum of an odd ring alternates in sign and ends up all rounding error."""
    refused = {chains.on_ring_energy: [], chains.on_ring_specific_heat: []}
    betas = [-1.0, -5.0, -10.0, -12.0, -15.0, -20.0, -25.0, -30.0, -40.0, -50.0, -100.0, -800.0]
    for beta in betas:
        for f, ref in zip(refused, _on_ring_mp(beta, n_sites, n, dps=100), strict=True):
            try:
                value = f(beta, n_sites, n)
            except ValueError as e:
                assert "cancels" in str(e)
                refused[f].append(beta)
            else:
                assert value == pytest.approx(ref, rel=1e-5)
    for bad in refused.values():
        # refused from some beta downwards, and never for an even ring
        assert bad == (betas[len(betas) - len(bad) :] if n_sites % 2 else [])
        assert -10.0 not in bad


def test_potts_enumeration_consistency():
    lat = square(3)
    jd = enumeration.potts_joint_dos(lat, 2)
    ji = enumeration.ising_joint_dos(lat)
    # q = 2 Potts with coupling 2K equals Ising with coupling K: E_potts = (E_ising - B) / 2
    beta = 0.3
    u_p = jd.average(2 * beta, lambda e, s: e)
    u_i = ji.average(beta, lambda e, m: e)
    assert u_p == pytest.approx((u_i - lat.n_bonds) / 2, abs=1e-12)
