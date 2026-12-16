"""Isaac Sim (PhysX) backend for the Franka Panda. Runs inside Isaac Sim's own Python."""

from __future__ import annotations

from contextlib import suppress

import numpy as np

from sensor_sim.robots.base import RobotSpec
from sensor_sim.sim.base import SIMS, BackendEntry, room_pose


def build_isaac(scene: str, room: dict, robot: RobotSpec):
    if robot.name != "franka_panda":
        raise NotImplementedError(f"this backend models franka_panda, received {robot.name}")
    from sensor_sim.errors import ClosedLoopError
    from sensor_sim.paths import data_root
    from sensor_sim.scenes.bundle import bundle_meshes
    from sensor_sim.scenes.goal_outline import goal_outline
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.sim.isaac.backend import IsaacFrankaEnv
    from sensor_sim.utils.events import event_line

    pose = room_pose(room)
    event_line(
        "place_goal",
        scene=scene,
        goal_position_m=room["goal_position_m"],
        goal_yaw_rad=pose["goal_yaw"],
        urdf="panda_arm_hand",
    )
    tee = load_setup_tee(data_root(), scene)
    # placement.json is authoritative for the T start: ``scenes snap`` moves it
    # onto the support surface, while empties.json keeps the authored blend pose.
    tee["position"] = np.asarray(room["t_position_m"], dtype=np.float64)
    env = IsaacFrankaEnv(
        pose.pop("goal"),
        **pose,
        meshes=bundle_meshes(data_root(), scene),
        tee=tee,
        goal_outline=goal_outline(room, tee),
        outline_width_m=room.get("outline_width_m"),
        gripper=float(room.get("gripper_m", 0.0)) / 0.04,
    )
    try:
        env.launch()
    except Exception as exc:
        with suppress(Exception):
            env.close()
        if isinstance(exc, ClosedLoopError):
            raise
        import sys

        event_line(
            "isaac_unavailable",
            python=sys.executable,
            detail=type(exc).__name__ + ":" + str(exc).replace(" ", "_")[:240],
        )
        raise ClosedLoopError("reason=isaac_unavailable") from exc
    return env


SIMS.register("isaac")(BackendEntry(build=build_isaac, needs_isaac=True))
