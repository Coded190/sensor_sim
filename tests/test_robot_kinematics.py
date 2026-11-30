"""URDF tree and forward kinematics for the SO-ARM101."""

import numpy as np

from sensor_sim.scene_gen.robot_kinematics import (
    CONTROLLED_JOINTS,
    RobotKinematicsError,
    deterministic_configurations,
    load_urdf,
    parse_urdf,
    rotation_error_deg,
    rpy_matrix,
)

URDF = "/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf"


def test_so_arm101_tree_and_controlled_order():
    model = load_urdf(URDF)
    assert model.root == "base_link"
    revolute = [joint.name for joint in model.joints if joint.joint_type == "revolute"]
    assert revolute == list(reversed(CONTROLLED_JOINTS))
    assert set(revolute) == set(CONTROLLED_JOINTS)
    assert model.joint("gripper_frame_joint").joint_type == "fixed"
    tcp = model.tcp_in_gripper()
    assert np.allclose(tcp[:3, 3], [-0.0079, -0.000218121, -0.0981274], atol=1e-9)
    approach = model.approach_axis_in_gripper()
    assert float(approach @ np.array([0.0, 0.0, -1.0])) > 0.99


def test_gripper_joint_does_not_move_the_fixed_tcp():
    model = load_urdf(URDF)
    closed = model.link_transforms(model.controlled_positions([0.0, 0.0, 0.0, 1.57, 0.0, 0.0]))
    open_gripper = model.link_transforms(model.controlled_positions([0.0, 0.0, 0.0, 1.57, 0.0, 1.0]))
    assert rotation_error_deg(closed["gripper_frame_link"], open_gripper["gripper_frame_link"]) < 1e-3
    assert np.linalg.norm(closed["gripper_frame_link"][:3, 3] - open_gripper["gripper_frame_link"][:3, 3]) < 1e-9
    assert rotation_error_deg(closed["moving_jaw_so101_v1_link"], open_gripper["moving_jaw_so101_v1_link"]) > 1.0


def test_fraction_configurations_stay_inside_limits_and_move_the_wrist():
    model = load_urdf(URDF)
    poses = deterministic_configurations(model)
    assert len(poses) == 6
    assert poses[0][3] == 1.57
    for pose in poses[1:]:
        assert _inside(model, pose)
    assert max(abs(poses[index][3] - poses[0][3]) for index in range(1, 6)) > 0.1
    assert max(abs(poses[index][4] - poses[0][4]) for index in range(1, 6)) > 0.1
    assert max(abs(poses[index][5] - poses[0][5]) for index in range(1, 6)) > 0.1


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


def _inside(model, pose) -> bool:
    positions = model.controlled_positions(pose)
    for name, value in positions.items():
        joint = model.joint(name)
        assert joint.lower is None or value >= joint.lower - 1e-9
        assert joint.upper is None or value <= joint.upper + 1e-9
    return True
