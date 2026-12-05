"""Goal closeness is a percent of the 4 cm expert approach."""

from sensor_sim.policy.rss_train import closeness_percent


def test_closeness_percent_anchors():
    assert closeness_percent(0.0) == 100.0
    assert closeness_percent(0.04) == 0.0
    assert closeness_percent(0.02) == 50.0
    assert closeness_percent(0.08) == 0.0
