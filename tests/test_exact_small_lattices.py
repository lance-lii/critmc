"""Exact checks of the Ising, Potts and O(n) updates on small lattices.

They cover geometries with doubled bonds (an extent of 2 makes both neighbours
along that axis the same site), non-square tori, the 2x2x2 cubic lattice, the
Ising ring, and O(n) spins on the two-site ring, always against enumeration or
a closed form.  Tolerance and error estimate follow tests/test_kernels.py.
"""

import numpy as np
import pytest
from conftest import assert_consistent
from scipy import special

from critmc import ON, Ising, Potts, Simulation, chain, cubic, hypercubic, square
from critmc.exact import enumeration

ALL_SINGLE_AND_CLUSTER = ["metropolis", "metropolis-random", "heatbath", "wolff", "sw"]


@pytest.mark.parametrize("updates", ALL_SINGLE_AND_CLUSTER)
@pytest.mark.parametrize("shape", [(2, 3), (3, 4), (2, 2, 2)], ids=str)
def test_ising_doubled_bonds_and_non_square_match_enumeration(shape, updates):
    lat = hypercubic(shape)
    jd = enumeration.ising_joint_dos(lat)
    beta = 0.3
    n = lat.n_sites
    sim = Simulation(Ising(lat), beta, updates, seed=7)
    sim.thermalize(1000)
    ts = sim.run(60_000)
    assert_consistent(ts["E"], jd.average(beta, lambda e, m: e))
    assert_consistent(ts["m2"], jd.average(beta, lambda e, m: (m / n) ** 2))


@pytest.mark.parametrize("updates", ["metropolis-random", "heatbath", "wolff", "sw"])
def test_ising_2x2_torus_matches_enumeration(updates):
    lat = square(2)
    jd = enumeration.ising_joint_dos(lat)
    beta = 0.3
    sim = Simulation(Ising(lat), beta, updates, seed=7)
    sim.thermalize(1000)
    ts = sim.run(60_000)
    assert_consistent(ts["E"], jd.average(beta, lambda e, m: e))
    assert_consistent(ts["m2"], jd.average(beta, lambda e, m: (m / 4) ** 2))


@pytest.mark.parametrize("updates", ["metropolis-random", "heatbath", "wolff", "sw"])
def test_ising_ring_matches_enumeration(updates):
    lat = chain(10)
    jd = enumeration.ising_joint_dos(lat)
    beta = 0.7
    sim = Simulation(Ising(lat), beta, updates, seed=4)
    sim.thermalize(1000)
    ts = sim.run(60_000)
    assert_consistent(ts["E"], jd.average(beta, lambda e, m: e))
    assert_consistent(ts["m2"], jd.average(beta, lambda e, m: (m / 10) ** 2))


@pytest.mark.parametrize("updates", ["metropolis", "heatbath", "wolff", "sw"])
@pytest.mark.parametrize("lat", [square(2), hypercubic((2, 3)), cubic(2)], ids=repr)
def test_potts_doubled_bonds_match_enumeration(lat, updates):
    q = 3
    jd = enumeration.potts_joint_dos(lat, q)
    beta = 0.6
    n = lat.n_sites
    sim = Simulation(Potts(lat, q), beta, updates, seed=9)
    sim.thermalize(1000)
    ts = sim.run(60_000)
    assert_consistent(ts["E"], jd.average(beta, lambda e, s: e))
    assert_consistent(ts["m2"], jd.average(beta, lambda e, s: (s / n**2 - 1.0) / (q - 1.0)))


@pytest.mark.parametrize(
    "updates", ["metropolis", "heatbath", "wolff", "sw", "metropolis+overrelax"]
)
@pytest.mark.parametrize("n_comp", [2, 3])
def test_on_two_site_ring_matches_closed_form(n_comp, updates):
    """chain(2) has two bonds between its sites, H = -2 S_0.S_1, so per site e = -<cos theta>
    at coupling 2 beta: I_1/I_0 for XY, the Langevin function for Heisenberg."""
    beta = 0.8
    k = 2.0 * beta
    exact = -special.i1(k) / special.i0(k) if n_comp == 2 else -(1.0 / np.tanh(k) - 1.0 / k)
    sim = Simulation(ON(chain(2), n_comp), beta, updates, seed=11)
    sim.thermalize(1000)
    ts = sim.run(60_000)
    assert_consistent(ts["e"], exact)
