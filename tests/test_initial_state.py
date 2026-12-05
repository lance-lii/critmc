import numpy as np
import pytest

from critmc import XY, Ising, Potts, Simulation, square


@pytest.mark.parametrize(
    "model, bad",
    [
        (Ising(square(4)), np.ones(3, dtype=np.int8)),
        (Ising(square(4)), np.ones(17, dtype=np.int8)),
        (Ising(square(4)), np.ones((4, 4), dtype=np.int8)),
        (Potts(square(4), 3), np.zeros(15, dtype=np.int8)),
        (XY(square(4)), np.ones(16)),
    ],
)
def test_state_of_the_wrong_shape_is_rejected(model, bad):
    with pytest.raises(ValueError, match="state has shape"):
        Simulation(model, 0.4, "metropolis", seed=1, state=bad)


@pytest.mark.parametrize("model", [Ising(square(4)), Potts(square(4), 3), XY(square(4))])
def test_state_of_the_right_shape_is_copied_and_used(model):
    given = model.initial_state("random", np.random.default_rng(0))
    keep = given.copy()
    sim = Simulation(model, 0.4, "metropolis", seed=1, state=given)
    sim.run(5)
    assert sim.start == "given"
    np.testing.assert_array_equal(given, keep)
