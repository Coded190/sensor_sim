"""The demos must be learnable from the wrist camera: T in view, bounded actions, visible corrections."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_sim.config import load_config
from sensor_sim.envs.disturb import WINDOW_STEPS, ApproachShoves
from sensor_sim.envs.factory import make_env
from sensor_sim.tasks.place_t.expert import ACTION_LIMIT_M, pinch_world, scripted_push

OVERRIDES = [
    "sim.type=fake",
    "task.start_view=true",
    "task.start_jitter_xy_m=0.02",
    "task.start_jitter_yaw_rad=0.17",
    "task.hand_jitter_xyz_m=0.02",
    "task.hand_jitter_yaw_rad=0.1",
]


def project(camera: dict, points: np.ndarray) -> np.ndarray:
    """Image fractions (u, v) of world points, v from the top."""
    origin = np.asarray(camera["origin_m"])
    look = np.asarray(camera["target_m"]) - origin
    look /= np.linalg.norm(look)
    right = np.cross(look, np.asarray(camera["up"]))
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    half = np.tan(np.radians(camera["fov_deg"]) / 2)
    offset = points - origin
    depth = offset @ look
    assert np.all(depth > 0)
    return np.stack([0.5 + 0.5 * (offset @ right) / depth / half, 0.5 - 0.5 * (offset @ up) / depth / half], axis=-1)


def test_every_start_has_the_t_and_the_goal_in_the_wrist_image():
    from sensor_sim.paths import data_root
    from sensor_sim.scenes.layout import load_setup_tee

    env = make_env(load_config(None, OVERRIDES), "kitchen1")
    corners = np.asarray(load_setup_tee(data_root(), "kitchen1")["vertices"], dtype=np.float64)
    pinches = []
    for seed in range(12):
        packet = env.reset(seed)
        pinches.append(pinch_world(packet["hand_pose"]))
        camera = packet["mitsuba_snapshot"]["wrist_camera"]
        # The fake starts the T at yaw 0, so place it at the goal's yaw as the scene does.
        for position in (packet["t_position"], packet["goal"]):
            yaw = packet["goal_yaw"]
            turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            centre = project(camera, corners @ turn.T + position).mean(axis=0)
            # Below 0.70 the gripper hides the counter.
            assert 0.15 < centre[0] < 0.85 and 0.05 < centre[1] < 0.70
    pinches = np.array(pinches)
    assert np.all(np.ptp(pinches, axis=0) > 0.01) and np.all(np.ptp(pinches, axis=0) <= 0.042)
    again = pinch_world(env.reset(3)["hand_pose"])
    np.testing.assert_allclose(again, pinches[3])


def test_the_authored_start_is_the_default():
    env = make_env(load_config(None, ["sim.type=fake"]), "kitchen1")
    first = env.reset(0)["state"]
    np.testing.assert_array_equal(first, env.reset(1)["state"])
    view = make_env(load_config(None, ["sim.type=fake", "task.start_view=true"]), "kitchen1").reset(0)["state"]
    assert np.abs(view[:7] - first[:7]).max() > 0.5


def test_expert_actions_never_exceed_one_control_step():
    packet = make_env(load_config(None, ["sim.type=fake"]), "kitchen1").reset(0)
    assert np.linalg.norm(pinch_world(packet["hand_pose"]) - packet["t_position"]) > 0.5
    assert np.linalg.norm(scripted_push(packet)[:3]) == pytest.approx(ACTION_LIMIT_M)


def test_shoves_are_seeded_sideways_and_stop_near_the_t():
    config = load_config(None, OVERRIDES)
    packet = make_env(config, "kitchen1").reset(0)
    shoves = ApproachShoves(5, offset_m=0.04, steps=3, count=2)
    np.testing.assert_array_equal(shoves.offsets, ApproachShoves(5, offset_m=0.04, steps=3, count=2).offsets)
    pushed = np.flatnonzero(shoves.offsets)
    assert len(pushed) == 6 and pushed.max() < WINDOW_STEPS
    assert np.all((np.abs(shoves.offsets[pushed]) >= 0.02) & (np.abs(shoves.offsets[pushed]) <= 0.04))
    step, label = int(pushed[0]), np.array([0.01, 0.0, -0.02, 0.01, 0.0], dtype=np.float32)
    moved = shoves(step, packet, label) - label
    stem = np.array([-np.sin(packet["t_yaw"]), np.cos(packet["t_yaw"])])
    assert np.linalg.norm(moved[:2]) == pytest.approx(abs(shoves.offsets[step]), rel=1e-4)
    assert abs(moved[:2] @ stem) < 1e-6 and np.all(moved[2:] == 0.0)
    np.testing.assert_array_equal(shoves(step, {**packet, "finger_force_peak_n": 1.0}, label), label)
    near = {**packet, "t_position": pinch_world(packet["hand_pose"])}
    np.testing.assert_array_equal(shoves(step, near, label), label)
    assert not ApproachShoves(5, offset_m=0.0, steps=3, count=2).offsets.any()


def test_arrival_reports_the_sideways_miss_once_the_hand_is_down():
    from sensor_sim.eval.evaluate import arrival

    packet = make_env(load_config(None, OVERRIDES), "kitchen1").reset(0)
    assert arrival(packet, 0) is None
    pinch = pinch_world(packet["hand_pose"])
    axis = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    down = {**packet, "t_yaw": 0.3, "t_position": pinch - 0.012 * axis - [0.0, 0.0, 0.01]}
    result = arrival(down, 7)
    assert result["step"] == 7 and result["lateral_m"] == pytest.approx(0.012)
