"""Wrist offset, T travel, and the absence of kitchen meshes."""

import numpy as np

from sensor_sim.policy.mitsuba_step import link_cube_matrix
from sensor_sim.policy.pose_snapshot import T_TRAVEL_M, build_snapshot
from sensor_sim.scene_gen.robot_kinematics import parse_urdf

URDF = """
<robot name="arm">
  <link name="base_link"/>
  <link name="shoulder_link"/>
  <link name="upper_arm_link"/>
  <link name="lower_arm_link"/>
  <link name="wrist_link"/>
  <link name="roll_link"/>
  <link name="gripper_link"/>
  <link name="gripper_frame_link"/>
  <joint name="shoulder_pan" type="revolute"><parent link="base_link"/><child link="shoulder_link"/><axis xyz="0 0 1"/></joint>
  <joint name="shoulder_lift" type="revolute"><parent link="shoulder_link"/><child link="upper_arm_link"/><axis xyz="0 1 0"/></joint>
  <joint name="elbow_flex" type="revolute"><parent link="upper_arm_link"/><child link="lower_arm_link"/><axis xyz="0 1 0"/></joint>
  <joint name="wrist_flex" type="revolute"><parent link="lower_arm_link"/><child link="wrist_link"/><axis xyz="0 1 0"/></joint>
  <joint name="wrist_roll" type="revolute"><parent link="wrist_link"/><child link="roll_link"/><axis xyz="1 0 0"/></joint>
  <joint name="gripper" type="revolute"><parent link="roll_link"/><child link="gripper_link"/><origin xyz="0 0.1 0"/><axis xyz="0 0 1"/></joint>
  <joint name="gripper_frame_joint" type="fixed">
    <parent link="gripper_link"/>
    <child link="gripper_frame_link"/>
    <origin xyz="0 0.05 0" rpy="0 1.57079632679 0"/>
  </joint>
</robot>
"""


def test_wrist_is_behind_tcp_and_t_moves():
    model = parse_urdf(URDF)
    first = build_snapshot(model, 1, physics_step=1)
    last = build_snapshot(model, 8, physics_step=8)
    assert "kitchen" not in first
    assert "geometry_prototypes" not in first
    origin = np.asarray(first["wrist_camera"]["origin_m"])
    target = np.asarray(first["wrist_camera"]["target_m"])
    gripper = np.asarray(first["link_matrices"]["gripper_link"])
    local = np.linalg.inv(gripper) @ np.array([*origin, 1.0])
    np.testing.assert_allclose(local[:3], (0.0025, 0.06157, -0.01877), atol=1e-8)
    assert local[1] > 0.04
    forward = target - origin
    forward = forward / np.linalg.norm(forward)
    local_forward = gripper[:3, :3].T @ forward
    assert local_forward[1] < -0.3
    assert local_forward[2] < -0.8
    assert abs(first["wrist_camera"]["fov_deg"] - 77.32) < 0.05
    assert first["wrist_camera"]["width"] == 512
    assert first["wrist_camera"]["height"] == 288
    delta = np.asarray(last["t_matrix"])[:3, 3] - np.asarray(first["t_matrix"])[:3, 3]
    assert abs(float(np.linalg.norm(delta)) - T_TRAVEL_M) < 1e-8
    from sensor_sim.policy.pose_snapshot import T_LIFT_M

    assert abs(first["t_matrix"][2][3] - first["link_matrices"]["base_link"][2][3] - T_LIFT_M) < 1e-8
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import ensure_dynamic

    scene = {"type": "scene"}
    ensure_dynamic(scene, ["gripper_link"])
    assert scene["dyn_t_stem"]["type"] == "instance"
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["type"] == "conductor"
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["material"] == "Cu"
    assert mi.variant()
    cube = link_cube_matrix(first["link_matrices"]["gripper_link"])
    scales = np.linalg.norm(cube[:3, :3], axis=0)
    np.testing.assert_allclose(scales, 0.02, atol=1e-8)
