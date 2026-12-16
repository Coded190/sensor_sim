from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.config import load_config
from sensor_sim.envs.factory import make_env
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.evaluate import eval_seed
from sensor_sim.paths import data_root
from sensor_sim.scenes.goal_outline import goal_outline, goal_transform
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.placement import load_placement
from sensor_sim.scenes.provenance import require_provenance, scene_provenance
from sensor_sim.sim.base import room_pose
from sensor_sim.sim.directional import check_arm, geometry, proposal, rectangle, split_seed

CONFIG = Path("configs/experiments/kitchen1-directional.yaml")


def test_10000_proposals():
    counts = np.zeros((4, 4), int)
    base = room_pose(load_placement("kitchen1"))["base"]
    for seed in range(10000):
        s = proposal(seed, 0)
        assert s == proposal(seed, 0)
        delta = np.subtract(s.goal, s.t)
        assert np.argmax([delta[1], delta[0], -delta[1], -delta[0]]) == seed % 4
        distance = np.linalg.norm(delta)
        assert 0.1 <= distance <= 0.18
        counts[seed % 4, int((distance - 0.1) / 0.02)] += 1
        try:
            geometry(s, base)
        except ClosedLoopError as e:
            assert "outside_support" in str(e) or "reach_or_overlap" in str(e)
            assert np.asarray(s.goal)[0] < -2.49 or np.asarray(s.goal)[0] > -2.06
    assert (counts == 625).all()


def test_holes_and_overlaps():
    a, b, c, d = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]])
    rectangle(np.array([[a, b, c], [c, d, a]]))
    for top in [[[a, b, c]], [[a, b, c], [a, b, d]]]:
        with pytest.raises(ClosedLoopError):
            rectangle(np.asarray(top))
    s = proposal(20000, 0)
    base = room_pose(load_placement("kitchen1"))["base"]
    for bad in (s.t, (-2.54, 0.46, 0.008289), (-2.3, 0.4, 0.008289)):
        with pytest.raises(ClosedLoopError):
            geometry(replace(s, goal=bad), base)


def test_directional_reset_and_replay():
    config = load_config(CONFIG)
    env = make_env(config, "kitchen1", backend="fake")
    room = load_placement("kitchen1")
    tee = load_setup_tee(data_root(), "kitchen1")
    original = goal_outline(room, tee)["vertices"]
    first = env.reset(20000)
    state = env.get_state()
    second = env.reset(20001)
    assert not np.allclose(first["goal"], second["goal"])
    for packet in (first, second):
        goal, yaw = packet["goal"], packet["goal_yaw"]
        transform = goal_transform(room, goal, yaw)
        target = goal_outline(dict(room, goal_position_m=goal, goal_yaw_rad=yaw), tee)
        np.testing.assert_allclose(original @ transform[:3, :3].T + transform[:3, 3], target["vertices"], atol=1e-6)
    with pytest.raises(ValueError, match="episode_start_mismatch"):
        env.set_state(state)
    assert env.reset(20000)["episode_start"] == first["episode_start"]
    with pytest.raises(ClosedLoopError, match="joint_limits"):
        check_arm(env.model, np.full(7, 100.0), env.base)
    assert eval_seed(config, 0) == 30000
    assert split_seed("train_pool", 0) == 22000
    with pytest.raises(ValueError):
        eval_seed(config, 128)


def test_identity_and_legacy():
    old = load_config(CONFIG, ("task.sampler=''", "sim.type=fake"))
    new = load_config(CONFIG, ("sim.type=fake",))
    env = make_env(old, "kitchen1")
    np.testing.assert_array_equal(env.reset(1)["goal"], env.reset(2)["goal"])
    for artifact in ("demos", "resume", "checkpoint", "eval"):
        with pytest.raises(ClosedLoopError, match="scene_provenance_mismatch"):
            require_provenance(
                scene_provenance(new, "kitchen1"), scene_provenance(old, "kitchen1"), Path(artifact), required=True
            )
