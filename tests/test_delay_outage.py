import numpy as np
import pytest
from scripts.experiments.delay_outage import CHUNK, STARTS, STEPS, action_at, lost

from sensor_sim.sim.directional import SPLITS


@pytest.mark.parametrize("delay", [0, 2, 4])
def test_each_action_runs_late_and_never_early(delay):
    plans = []
    for tick in range(STEPS):
        if tick % CHUNK == 0:
            plans.append((tick, np.tile(tick + np.arange(CHUNK), (5, 1)).T))
        action = action_at(plans, tick, delay)
        # Each planned action carries the tick it was meant for.
        assert action[0] == (0 if tick < delay else tick - delay)


def test_loss_patterns():
    ticks = range(0, STEPS, CHUNK)
    counts = {p: sum(lost(p, t) for t in ticks) for p in ("none", "intermittent", "burst", "absent")}
    assert counts == {"none": 0, "intermittent": 3, "burst": 3, "absent": 16}


def test_starts_are_whole_quartets_outside_the_evaluation():
    low, high = SPLITS["train_pool"]
    assert low + 500 <= STARTS[0] and STARTS[-1] <= high
    assert STARTS[0] % 4 == 0 and len(STARTS) % 4 == 0
