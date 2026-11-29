"""Simulation must reject sequential Metropolis alone where it is not ergodic.

Typewriter-order Metropolis, alone or repeated, must raise for two-state spins
(zero-field Ising, q = 2 Potts) on rings of three or more sites and on the
2 x 2 torus.  Ergodic combinations (random-order Metropolis, heat bath, Wolff,
a nonzero field, q = 3 Potts, other lattices) must still be accepted.
"""

import pytest

from critmc import Ising, Potts, Simulation, chain, square, triangular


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
