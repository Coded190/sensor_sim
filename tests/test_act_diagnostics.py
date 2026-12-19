import numpy as np
import pytest
from scripts.experiments import easy_act
from scripts.experiments.act_framing import required_fov, transform
from scripts.experiments.act_offline_review import goal_screen

from sensor_sim.config import load_config


def test_easy_regression():
    c = load_config(easy_act.CONFIG, list(easy_act.OVERRIDES))
    assert (c.sensors.film_px, c.sensors.spp, c.collect.episodes, c.train.steps, c.eval.episodes) == (
        256,
        32,
        50,
        12500,
        30,
    )
    assert c.task.start_view and c.collect.disturb_m == 0.04 and not c.task.sampler
    assert [easy_act.seed_config(i).train.seed for i in range(3)] == [-1, 1, 2]
    records = [
        dict(
            study=dict(train_seed=i, demos=50),
            condition="s0_rgb",
            sensor_version="physical",
            policy="act",
            eval_mode="sync",
            n_action_steps=8,
            steps=125,
            episodes=[dict(seed=10000 + j, success=int(j < n), view_matched=1) for j in range(30)],
        )
        for i, n in enumerate(easy_act.HISTORICAL)
    ]
    assert easy_act.summarize(records)["descriptive_delta_pp"] == pytest.approx(0)
    records[0]["episodes"].reverse()
    with pytest.raises(ValueError):
        easy_act.summarize(records)


def test_framing():
    cam = dict(origin_m=[0.0, 0.0, 0.0], target_m=[0.0, 0.0, 1.0], up=[0.0, 1.0, 0.0])
    pts = transform(np.array([[1, 0, 0], [0, 0, -2]]), [0, 0, 1], np.pi / 2)
    fov = required_fov(cam, pts)
    assert fov[0] == pytest.approx(90) and fov[1] >= 180
    images = np.zeros((2, 8, 8, 3), np.uint8)
    images[0, 0, 0, 1] = 255
    images[1, :, :, 0] = 255
    count, edge = goal_screen(images)
    assert count.tolist() == [1, 0] and edge.tolist() == [True, False]
