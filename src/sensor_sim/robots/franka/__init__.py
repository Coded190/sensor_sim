"""Franka Emika Panda: URDF, kinematics-based control, wrist camera and arm meshes."""

from __future__ import annotations

from sensor_sim.robots.base import ROBOTS, RobotSpec


@ROBOTS.register("franka_panda")
def franka_panda() -> RobotSpec:
    from sensor_sim.robots.franka.spec import PANDA_STATE_NAMES, PANDA_URDF

    return RobotSpec(
        name="franka_panda",
        urdf=PANDA_URDF,
        state_names=PANDA_STATE_NAMES,
        # Pinch-point translation (m), yaw increment (rad), gripper command in [0, 1].
        action_names=("dx", "dy", "dz", "dyaw", "gripper"),
        end_effector_link="panda_hand",
    )
