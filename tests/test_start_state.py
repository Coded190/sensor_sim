"""Loader checks for the SO-ARM101 start-state artifact."""

import json
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.start_state import (
    EXTENSION_SEGMENTS,
    URDF_PATH,
    StartStateError,
    apply_base_pose,
    apply_explicit_joint_override,
    extension_metric,
    gripper_command,
    identify_mount_face,
    ordered_joint_vector,
    require_qualified_start_state,
    planar_faces,
    validate_start_state,
)

ROOT = Path("/home/cmoore/sensor_sim")
MANIFEST = ROOT / "dataset" / "task_scene" / "scenes" / "pick_can" / "scene_manifest.json"
TABLE = ROOT / "dataset" / "task_scene" / "library" / "table_dining" / "1.0.0" / "geometry" / "collision.obj"
CONFIG = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/so_arm101.py")


def _digest(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid() -> dict:
    return {
        "schema_version": "so_arm101_start_state_v1",
        "units": {"length": "m", "angle": "rad", "quaternion": "wxyz"},
        "scene_id": "pick_and_place_1",
        "manifest_sha256": _digest(MANIFEST),
        "urdf_sha256": _digest(URDF_PATH),
        "robot_config_sha256": _digest(CONFIG),
        "table_collision_sha256": _digest(TABLE),
        "mount_type": "tabletop",
        "root_position_m": [0.1, -0.2, 0.85],
        "root_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "joint_names": list(CONTROLLED_JOINTS),
        "joint_position_rad": [0.0, 0.2, -0.2, 0.4, 0.1, 0.5],
        "joint_position_target_rad": [0.0, 0.2, -0.2, 0.4, 0.1, 0.5],
        "joint_velocity_rad_s": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "source_paths": {
            "urdf": str(URDF_PATH),
            "robot_config": str(CONFIG),
            "manifest": str(MANIFEST),
            "table_collision": str(TABLE),
        },
    }


def test_valid_document_passes():
    validate_start_state(_valid())


def test_missing_field_is_rejected():
    data = _valid()
    del data["root_position_m"]
    with pytest.raises(StartStateError, match="missing_fields"):
        validate_start_state(data, verify_hashes=False)


def test_wrong_joint_order_is_rejected():
    data = _valid()
    data["joint_names"] = list(reversed(CONTROLLED_JOINTS))
    with pytest.raises(StartStateError, match="joint_order"):
        validate_start_state(data, verify_hashes=False)


def test_unknown_joint_name_is_rejected():
    with pytest.raises(StartStateError, match="unknown_joint"):
        ordered_joint_vector({"shoulder_pan": 0.0, "elbow": 0.1})


def test_joint_mapping_uses_controlled_order():
    values = {name: float(index) for index, name in enumerate(CONTROLLED_JOINTS)}
    shuffled = {name: values[name] for name in reversed(CONTROLLED_JOINTS)}
    assert ordered_joint_vector(shuffled) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_non_unit_quaternion_is_rejected():
    data = _valid()
    data["root_quaternion_wxyz"] = [2.0, 0.0, 0.0, 0.0]
    with pytest.raises(StartStateError, match="quaternion_norm"):
        validate_start_state(data, verify_hashes=False)


def test_out_of_limit_joint_is_rejected():
    data = _valid()
    data["joint_position_rad"] = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0]
    data["joint_position_target_rad"] = data["joint_position_rad"]
    with pytest.raises(StartStateError, match="joint_limit"):
        validate_start_state(data, verify_hashes=False)


def test_non_finite_value_is_rejected():
    data = _valid()
    data["root_position_m"] = [0.0, float("nan"), 0.0]
    with pytest.raises(StartStateError, match="non_finite"):
        validate_start_state(data, verify_hashes=False)


def test_wrong_units_are_rejected():
    data = _valid()
    data["units"] = {"length": "cm", "angle": "deg", "quaternion": "xyzw"}
    with pytest.raises(StartStateError, match="units"):
        validate_start_state(data, verify_hashes=False)


def test_hash_mismatch_is_rejected():
    data = _valid()
    data["urdf_sha256"] = "0" * 64
    with pytest.raises(StartStateError, match="hash_mismatch"):
        validate_start_state(data)


def test_pedestal_mount_requires_geometry(tmp_path):
    data = _valid()
    data["mount_type"] = "evaluation_pedestal"
    with pytest.raises(StartStateError, match="pedestal_geometry_missing"):
        validate_start_state(data, verify_hashes=False)
    mesh = tmp_path / "pedestal.obj"
    mesh.write_text("o pedestal\n", encoding="utf-8")
    data["evaluation_pedestal"] = {"mesh_path": str(mesh), "mesh_sha256": "0" * 64}
    with pytest.raises(StartStateError, match="pedestal_hash_mismatch"):
        validate_start_state(data, verify_hashes=False)


def test_override_without_a_reason_is_rejected():
    robot = _FakeRobot()
    with pytest.raises(StartStateError, match="override_reason_missing"):
        apply_explicit_joint_override(robot, [0.0, 0.1, -0.1, 0.2, 0.0, 0.4], "")


def test_base_pose_is_written_in_wxyz_order():
    robot = _FakeRobot()
    apply_base_pose(robot, _valid())
    pose = robot.calls[0][1][0]
    velocity = robot.calls[1][1][0]
    assert pose == [0.1, -0.2, 0.85, 1.0, 0.0, 0.0, 0.0]
    assert velocity == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_explicit_override_preserves_controlled_order():
    robot = _FakeRobot()
    apply_explicit_joint_override(robot, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "stage3_fk_configuration")
    assert robot.calls[0][1][0] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert robot.joint_override_reason == "stage3_fk_configuration"


def test_extension_uses_the_shoulder_to_tcp_segments():
    model = load_urdf(URDF_PATH)
    denominator = sum(float(np.linalg.norm(model.joint(name).origin[:3, 3])) for name in EXTENSION_SEGMENTS)
    metric = extension_metric(model, model.controlled_positions([0.0, 1.05, -1.05, 1.05, 0.0, 1.0]), np.eye(4))
    assert metric["denominator_m"] == pytest.approx(denominator)
    assert metric["segments"][0]["joint"] == "elbow_flex"
    assert metric["segments"][-1]["joint"] == "gripper_frame_joint"
    assert 0.0 < metric["ratio"] < 1.5


def test_gripper_command_is_seventy_five_percent_from_the_closed_limit():
    model = load_urdf(URDF_PATH)
    command = gripper_command(model)
    joint = model.joint("gripper")
    assert command["positive_command_opens"] is True
    assert command["status"] == "command"
    assert command["command_rad"] == pytest.approx(joint.lower + 0.75 * (joint.upper - joint.lower))


def test_largest_downward_box_face_is_planar():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
    found = planar_faces(vertices, faces)
    bottom = found[0]
    assert bottom["area_m2"] == pytest.approx(1.0)
    assert bottom["normal"][2] < -0.99


def test_real_base_mount_face_has_no_geometry_below_it():
    mount = identify_mount_face(load_urdf(URDF_PATH))
    assert mount["status"] == "identified"
    assert mount["below_count"] == 0
    assert mount["normal_base"][2] < -0.99
    assert mount["area_m2"] > 0.001


def test_missing_artifact_is_a_hard_failure(tmp_path: Path):
    with pytest.raises(StartStateError, match="start_state_not_qualified"):
        require_qualified_start_state(tmp_path)


class _FakeRobot:
    def __init__(self):
        self.calls = []

    def write_root_pose_to_sim(self, pose):
        self.calls.append(("pose", pose))

    def write_root_velocity_to_sim(self, velocity):
        self.calls.append(("velocity", velocity))

    def find_joints(self, names, preserve_order=False):
        return list(range(len(names))), list(names)

    def write_joint_state_to_sim(self, position, velocity, joint_ids=None):
        self.calls.append(("joints", position))

    def set_joint_position_target(self, target, joint_ids=None):
        self.calls.append(("target", target))

    def write_data_to_sim(self):
        self.calls.append(("write", None))
