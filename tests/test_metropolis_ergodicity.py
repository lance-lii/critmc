"""Simulation must reject sequential Metropolis alone where it is not ergodic.

Typewriter-order Metropolis, alone or repeated, must raise for two-state spins
(zero-field Ising, q = 2 Potts) on rings of three or more sites and on the
2 x 2 torus.  Ergodic combinations (random-order Metropolis, heat bath, Wolff,
a nonzero field, q = 3 Potts, other lattices) must still be accepted.  At
beta = 0 every flip is accepted, so there the same schedule must raise for
two-state spins on every lattice and in any field.
"""

import numpy as np
import pytest

from critmc import J1J2, ON, Ising, Potts, Simulation, chain, square, triangular


@pytest.mark.parametrize(
    "model",
    [Ising(chain(8)), Ising(chain(3)), Ising(square(2)), Potts(chain(8), 2), Potts(square(2), 2)],
    ids=repr,
)
def test_sequential_metropolis_is_rejected_where_it_is_not_ergodic(model):
    """Typewriter Metropolis alone never reaches most states of a two-state ring.

    Zero-energy flips are always accepted, so in typewriter order they cascade
    deterministically: from the ordered state only 2L of the 2^L ring states
    are reachable (on Ising(chain(16)) at beta = 1 the chain converged to
    e = -0.244 instead of the exact -0.769).  On the 2 x 2 torus the states
    with one reversed spin on site 1 or 2 form closed two-cycles.
    """
    with pytest.raises(ValueError, match="not ergodic"):
        Simulation(model, 0.5, "metropolis", seed=1)
    with pytest.raises(ValueError, match="not ergodic"):
        Simulation(model, 0.5, "2*metropolis", seed=1)


@pytest.mark.parametrize(
    "model, updates",
    [
        (Ising(chain(8)), "metropolis-random"),
        (Ising(chain(8)), "heatbath"),
        (Ising(chain(8)), "metropolis+heatbath"),
        (Ising(chain(8)), "wolff"),
        (Ising(chain(8), h=0.4), "metropolis"),
        (Ising(chain(2)), "metropolis"),
        (Ising(square(3)), "metropolis"),
        (Ising(triangular(2)), "metropolis"),
        (Potts(chain(8), 3), "metropolis"),
    ],
    ids=str,
)
def test_ergodic_combinations_are_still_accepted(model, updates):
    Simulation(model, 0.5, updates, seed=1)


TWO_STATE = [Ising(square(16)), Ising(square(16), h=0.3), Potts(square(16), 2), J1J2(8, 0.7)]


@pytest.mark.parametrize("model", TWO_STATE, ids=repr)
def test_sequential_metropolis_is_rejected_at_infinite_temperature(model):
    """At beta = 0 each sweep flips every spin, so the chain alternates s <-> -s.

    The energy never moved from that of the initial state, whatever it was
    (e = -0.125 without an error bar on Ising(square(16)); exact 0).
    """
    for updates in ("metropolis", "2*metropolis"):
        with pytest.raises(ValueError, match="beta = 0; use 'heatbath' instead"):
            Simulation(model, 0.0, updates, seed=1)
    Simulation(model, 1e-3, "metropolis", seed=1)


@pytest.mark.parametrize("model", TWO_STATE, ids=repr)
@pytest.mark.parametrize("updates", ["metropolis+heatbath", "metropolis-random", "heatbath"])
def test_other_schedules_still_sample_infinite_temperature(model, updates):
    e = Simulation(model, 0.0, updates, seed=1).run(4000)["e"]
    assert len(np.unique(e)) > 10
    assert e.mean() == pytest.approx(-1.0 if model.kind == "potts" else 0.0, abs=0.02)


@pytest.mark.parametrize("model", [Potts(square(16), 3), ON(square(16), 2)], ids=repr)
def test_metropolis_with_a_random_proposal_is_accepted_at_infinite_temperature(model):
    e = Simulation(model, 0.0, "metropolis", seed=1).run(4000)["e"]
    assert e.mean() == pytest.approx(-2 / 3 if model.kind == "potts" else 0.0, abs=0.02)
