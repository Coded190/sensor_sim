"""Schema checks for articulated_state_v1."""

import copy
from pathlib import Path

import pytest

from sensor_sim.scene_gen.articulated_state import ArticulatedStateError, read_record, validate_record, write_record
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS


def _pose():
    return {"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "source": "rigid_body"}


def _object(source):
    pose = _pose()
    pose["source"] = source
    pose["linear_velocity_m_s"] = [0.0, 0.0, 0.0]
    pose["angular_velocity_rad_s"] = [0.0, 0.0, 0.0]
    return pose


def _frame(index, time_s):
    zeros = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
    return {
        "frame_index": index,
        "simulation_step": index + 1,
        "time_s": time_s,
        "joint_position_rad": list(zeros),
        "joint_velocity_rad_s": [0.0] * 6,
        "joint_target_rad": list(zeros),
        "root_pose": _pose(),
        "links": {"gripper_link": _pose(), "gripper_frame_link": {**_pose(), "source": "derived"}},
        "tcp_pose": _pose(),
        "pinch_center": {"status": "unqualified", "position_m": None, "provenance": "stage2_pad_audit_blocked"},
        "objects": {"table_0": _object("authored"), "can_0": _object("simulated")},
        "contact": {"status": "measured", "events": []},
    }


def _record():
    return {
        "schema_version": "articulated_state_v1",
        "coordinate_convention": {"up": "z", "units": "m", "quaternion": "wxyz", "handedness": "right"},
        "scene_id": "pick_and_place_1",
        "manifest_sha256": "abc",
        "urdf_sha256": "def",
        "visual_binding_sha256": "ghi",
        "backend": {"name": "isaaclab", "device": "cpu", "timestep_s": 1.0 / 120.0, "isaaclab": "0.47.2", "isaacsim": "5.1.0"},
        "joint_names": list(CONTROLLED_JOINTS),
        "frames": [_frame(0, 0.01), _frame(1, 0.02), _frame(2, 0.03)],
        "contact_qualification": {"status": "measured", "positive_control_collider": "/World/Cube"},
    }


def test_round_trip_preserves_joint_order_and_time(tmp_path: Path):
    written = write_record(tmp_path / "record.json", _record())
    loaded = read_record(Path(written["path"]))
    assert loaded["joint_names"] == list(CONTROLLED_JOINTS)
    assert [frame["time_s"] for frame in loaded["frames"]] == [0.01, 0.02, 0.03]


def test_shuffled_joints_bad_quaternion_and_unqualified_pinch_are_rejected():
    shuffled = _record()
    shuffled["joint_names"] = list(reversed(CONTROLLED_JOINTS))
    with pytest.raises(ArticulatedStateError, match="joint_order"):
        validate_record(shuffled)
    bad = _record()
    bad["frames"][0]["tcp_pose"]["quaternion_wxyz"] = [0.2, 0.0, 0.0, 0.0]
    with pytest.raises(ArticulatedStateError, match="quaternion"):
        validate_record(bad)
    pinch = _record()
    pinch["frames"][0]["pinch_center"]["position_m"] = [0.0, 0.0, 0.0]
    with pytest.raises(ArticulatedStateError, match="unqualified_pinch"):
        validate_record(pinch)


def test_missing_hash_non_monotonic_time_and_unmeasured_events_are_rejected():
    missing = _record()
    missing["urdf_sha256"] = ""
    with pytest.raises(ArticulatedStateError, match="urdf_sha256"):
        validate_record(missing)
    backward = _record()
    backward["frames"][2]["time_s"] = 0.02
    with pytest.raises(ArticulatedStateError, match="time_not_monotonic"):
        validate_record(backward)
    events = copy.deepcopy(_record())
    events["frames"][0]["contact"] = {"status": "not_measured", "events": [{"type": "CONTACT_FOUND"}]}
    with pytest.raises(ArticulatedStateError, match="unmeasured_contact_events"):
        validate_record(events)
