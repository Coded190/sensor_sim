"""CPU checks for the Panda default, sensor fidelity, and zero-init ACT fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sensor_sim.policy.franka_placement import PANDA_URDF, load_panda
from sensor_sim.policy.nets import PolicyNet
from sensor_sim.policy.sensor_metrics import (
    depth_mae,
    event_image,
    fps_from_frames,
    is_realtime,
    median_after_warmup,
    stokes_mae,
    vector_mae,
)
from sensor_sim.policy.sensor_questions import diminishing_at, goal_is_measured, increments, order_by_gain, paired_difference
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, PANDA_JOINTS, RobotKinematicsError, deterministic_configurations, parse_urdf

ROOT = Path(__file__).resolve().parents[1]
SO101 = """<?xml version="1.0"?>
<robot name="so101">
  <link name="base"/>
  <link name="shoulder"/>
  <link name="lift"/>
  <link name="elbow"/>
  <link name="flex"/>
  <link name="roll"/>
  <link name="grip"/>
  <joint name="shoulder_pan" type="revolute"><parent link="base"/><child link="shoulder"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
  <joint name="shoulder_lift" type="revolute"><parent link="shoulder"/><child link="lift"/><axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
  <joint name="elbow_flex" type="revolute"><parent link="lift"/><child link="elbow"/><axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
  <joint name="wrist_flex" type="revolute"><parent link="elbow"/><child link="flex"/><axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
  <joint name="wrist_roll" type="revolute"><parent link="flex"/><child link="roll"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
  <joint name="gripper" type="prismatic"><parent link="roll"/><child link="grip"/><axis xyz="0 0 1"/><limit lower="0" upper="1"/></joint>
</robot>
"""


def test_panda_loads_without_the_so101_flag():
    model = load_panda(PANDA_URDF)
    assert model.controlled_joint_names == PANDA_JOINTS
    positions = model.controlled_positions([0.0] * 7)
    assert list(positions) == list(PANDA_JOINTS)
    with pytest.raises(RobotKinematicsError, match="so101_pose"):
        deterministic_configurations(model)


def test_so101_fixture_still_accepts_six_positions():
    model = parse_urdf(SO101)
    assert model.controlled_joint_names == CONTROLLED_JOINTS
    assert len(model.controlled_positions([0.0] * 6)) == 6


def test_stokes_and_depth_masks():
    coarse = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    physical = np.array([[[0.0, 0.0], [0.0, 0.0]]])
    s0 = np.array([[1e-6, 2e-4]])
    mae, count = stokes_mae(coarse, physical, s0)
    assert count == 1
    assert mae == pytest.approx(0.5)
    estimate = np.array([0.01, 0.2, 9.0])
    reference = np.array([0.2, 0.4, 1.0])
    depth, depth_count = depth_mae(estimate, reference)
    assert depth_count == 1
    assert depth == pytest.approx(0.2)
    assert vector_mae(np.array([0.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)
    image = event_image(np.array([[0.0, 2.0]]), np.array([[0.0, 0.0]]), np.array([[4.0, 0.0]]))
    assert image.shape[-1] == 3
    assert image[0, 1, 0] == pytest.approx(1.0)


def test_fps_drops_frame_1_and_the_realtime_gate():
    frames = [1.0, 0.04, 0.04, 0.04]
    assert median_after_warmup(frames) == pytest.approx(0.04)
    assert fps_from_frames(frames) == pytest.approx(25.0)
    assert is_realtime(0.04) == 1
    assert is_realtime(0.10) == 0


def test_zero_init_sensor_and_imu_match_rgb_until_one_step():
    torch.manual_seed(0)
    model = PolicyNet("act", use_second=False, sensors=("stereo",))
    rgb = torch.randn(2, 3, 32, 32)
    state = torch.randn(2, 8)
    stereo = torch.randn(2, 3, 32, 32)
    imu = torch.randn(2, 6)
    model.eval()
    with torch.no_grad():
        baseline = model(rgb, state)
        with_sensors = model(rgb, state, extras={"stereo": stereo}, imu=imu)
    assert torch.allclose(baseline, with_sensors, atol=1e-5)
    model.train()
    loss = model(rgb, state, extras={"stereo": stereo}, imu=imu).sum()
    loss.backward()
    torch.optim.SGD([model.sensor_vit["stereo"].out.weight], lr=1e-2).step()
    model.eval()
    with torch.no_grad():
        changed = model(rgb, state, extras={"stereo": stereo})
        untouched = model(rgb, state, extras={"stereo": torch.zeros_like(stereo)})
    assert not torch.allclose(changed, untouched, atol=1e-6)


def test_scene_scores_leave_a_missing_room_out_and_block_rq():
    from sensor_sim.policy.sensor_questions import rq_blocked, scene_sensor_table

    rows = []
    for seed, base, stokes, stereo in ((0, 0.2, 0.5, 0.3), (1, 0.4, 0.4, 0.6)):
        rows.append({"scene": "ultramodern", "condition": "s0_rgb", "seed": seed, "steps": 12500, "success_rate": base})
        rows.append({"scene": "ultramodern", "condition": "stokes", "seed": seed, "steps": 12500, "success_rate": stokes})
        rows.append({"scene": "ultramodern", "condition": "stereo", "seed": seed, "steps": 12500, "success_rate": stereo})
    rows.append({"scene": "ultramodern", "condition": "imu", "seed": 0, "steps": 100, "success_rate": 1.0})
    table = scene_sensor_table(rows)
    assert "kitchen1" not in table["scenes"]
    assert table["scenes"]["ultramodern"]["stokes"]["mean"] == pytest.approx((0.3 + 0.0) / 2)
    assert table["scenes"]["ultramodern"]["stereo"]["mean"] == pytest.approx((0.1 + 0.2) / 2)
    assert "imu" not in table["scenes"]["ultramodern"]
    assert table["headline_stokes_minus_s0"] == table["scenes"]["ultramodern"]["stokes"]["mean"]
    assert rq_blocked({"status": "unset"}) is True
    assert rq_blocked({"status": "measured_pending_review", "goal_position_m": [0.1, 0.2, 0.7]}) is False


def test_rq_scores_and_the_goal_gate():
    pair = paired_difference([0.4, 0.5, 0.6], [0.2, 0.5, 0.4])
    assert pair["mean"] == pytest.approx((0.2 + 0.0 + 0.2) / 3)
    order = order_by_gain({"events": 0.1, "stereo": 0.4, "imu": 0.4, "polarization": -0.1, "itof": 0.2})
    assert order[0] == "stereo"
    steps = increments([0.2, 0.5, 0.7, 0.75])
    assert steps[0] is None
    assert diminishing_at(steps) == 2
    assert goal_is_measured({"status": "unset"}) is False
    assert goal_is_measured({"status": "measured_pending_review", "goal_position_m": [0.1, 0.2, 0.7]}) is True


@pytest.mark.skipif(
    not (ROOT / "reports/multimodal_frames/kitchen1/props/scene.blend").is_file(),
    reason="scene_missing",
)
def test_kitchen1_benchmark_waits_for_a_gpu():
    from scripts.policy.run_sensor_benchmark import main

    main()
