"""Panda placement geometry, URDF parsing and the event-line log format."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.robots.franka.placement import (
    REACH_M,
    ROOMS,
    base_matrix,
    fingertip_z,
    forced_unreachable,
    lock_wrist_pitch,
    mark_in_central_band,
    measure_mesh,
    project_mark,
    resolve_blends,
    save_topdown,
    support_surfaces,
    synthetic_room,
    wrist_camera_world,
    wrist_offset,
)
from sensor_sim.robots.franka.spec import PANDA_JOINTS, PANDA_URDF, link_transforms_ready, load_panda
from sensor_sim.robots.kinematics import (
    RobotKinematicsError,
    deterministic_configurations,
    parse_urdf,
    rpy_matrix,
)
from sensor_sim.utils.events import EVAL_KEYS, event_line, missing_keys

ROOT = Path(__file__).resolve().parents[1]


def test_fingertip_and_wrist_translation():
    model = load_panda()
    tip = fingertip_z(model)
    assert tip > 0.0584
    wrist = wrist_offset(tip)
    assert wrist["translation_m"][2] == pytest.approx(tip - 0.05)
    assert wrist["translation_m"][0] == 0.0
    assert wrist["translation_m"][1] == 0.0
    assert wrist["parent"] == "panda_hand"


def test_mark_on_the_optical_axis_is_the_center_pixel():
    camera = wrist_camera_world(np.eye(4), np.zeros(3), 0.0)
    pixel = project_mark(camera, np.array([0.0, 0.0, 1.0]), 512, 512, 77.3)
    assert pixel[0] == pytest.approx(256.0, abs=0.5)
    assert pixel[1] == pytest.approx(256.0, abs=0.5)


def test_pitch_steps_until_the_mark_is_in_the_central_band():
    locked = lock_wrist_pitch(np.eye(4), np.zeros(3), 0.0, np.array([0.8, 0.0, 1.0]))
    assert locked["status"] == "locked"
    assert mark_in_central_band(tuple(locked["pixel"]), 512, 512)


def test_synthetic_room_is_inside_reach_and_two_meter_mark_is_not():
    model = load_panda()
    vertices, faces = synthetic_room()
    placed = measure_mesh(model, vertices, faces)
    assert placed["reason"] == ""
    assert placed["distance_m"] <= REACH_M
    assert placed["status"] == "measured_pending_review"
    hand_error = _hand_error(model, placed)
    assert hand_error < 0.02

    surfaces = support_surfaces(vertices, faces)
    figure = save_topdown(
        Path("reports/rss_place_t/synthetic/topdown.png"),
        surfaces["support"]["centroids"],
        placed["base_position_m"][:2],
        placed["goal_position_m"][:2],
    )
    assert figure.is_file() and figure.stat().st_size > 1000
    assert figure.read_bytes().startswith(b"\x89PNG")
    missed = forced_unreachable(model)
    assert missed["reason"] == "unreachable"
    assert missed["status"] == "unset"


def _hand_error(model, placed) -> float:
    from sensor_sim.robots.franka.spec import PANDA_JOINTS

    joints = {name: value for name, value in zip(PANDA_JOINTS, placed["joints_rad"], strict=True)}
    base = base_matrix(placed["base_position_m"], placed["base_yaw_rad"])
    hand = link_transforms_ready(model, joints, base)["panda_hand"]
    target = np.asarray(placed["goal_position_m"]) + np.array([0.0, 0.0, 0.10])
    position = float(np.linalg.norm(hand[:3, 3] - target))
    approach = float(np.dot(hand[:3, 2], np.array([0.0, 0.0, -1.0])))
    assert approach > 0.98
    return position


def test_eval_line_has_the_recorded_keys():
    line = event_line(
        "eval",
        task_id="place_t",
        policy="act",
        scene="kitchen1",
        condition="stokes",
        seed=0,
        spp=32,
        resolution="512x512",
        episode_steps=100,
        control_hz=20,
        state_dim=8,
        goal_position_m=[0.1, 0.2, 0.7],
        goal_yaw_rad=0.3,
        wrist_translation_m=[0.0, 0.0, 0.04],
        wrist_pitch_deg=-20.0,
        gpu=1,
        free_mib_at_start=30000,
        success=0,
        position_error_m=0.01,
        yaw_error_rad=0.02,
        gripper_open=1,
    )
    assert missing_keys(line, EVAL_KEYS) == []
    assert line.startswith("event=eval ")


def test_missing_blends_are_scene_missing():
    found = resolve_blends(ROOT)
    kitchen = ROOT / ROOMS["kitchen1"]
    if kitchen.is_file():
        assert len(found) == 3
    else:
        assert found == []


@pytest.mark.skipif(
    not (ROOT / ROOMS["kitchen1"]).is_file(),
    reason="scene_missing",
)
def test_kitchen1_wrist_still_uses_the_waiter():
    import importlib.util

    script = ROOT / "scripts/archive/policy_helpers/measure_place_t.py"
    spec = importlib.util.spec_from_file_location("measure_place_t", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.kitchen1_still(ROOT / ROOMS["kitchen1"])
    assert "CUDA_VISIBLE_DEVICES" in os.environ


def test_rpy_is_yaw_pitch_roll_composition():
    roll, pitch, yaw = 0.2, -0.3, 0.4
    matrix = rpy_matrix(roll, pitch, yaw)
    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(matrix, rz @ ry @ rx)


def test_missing_parent_and_duplicate_joint_are_rejected():
    broken = """<robot name="x"><link name="a"/><joint name="j" type="fixed"><parent link="missing"/><child link="a"/></joint></robot>"""
    try:
        parse_urdf(broken)
    except RobotKinematicsError as exc:
        assert "missing_link" in str(exc)
    else:
        raise AssertionError("reason=missing_parent_accepted")
    duplicate = """<robot name="x"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint><joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint></robot>"""
    try:
        parse_urdf(duplicate)
    except RobotKinematicsError as exc:
        assert "duplicate_joint" in str(exc)
    else:
        raise AssertionError("reason=duplicate_joint_accepted")


def test_panda_loads_without_the_so101_flag():
    model = load_panda(PANDA_URDF)
    assert model.controlled_joint_names == PANDA_JOINTS
    positions = model.controlled_positions([0.0] * 7)
    assert list(positions) == list(PANDA_JOINTS)
    with pytest.raises(RobotKinematicsError, match="so101_pose"):
        deterministic_configurations(model)
