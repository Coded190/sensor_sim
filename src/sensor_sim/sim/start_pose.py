"""Hand start poses: a pose behind the T that has the T and the goal in the wrist image, and its per-seed jitter.

The authored kitchen1 start pose is 0.8 m from the T and its wrist camera does
not see the T. The expert read the T pose from the simulator and flew over it
blind, so policies trained on those demos learned one fixed flight and ignored
where the T was. From the view pose everything the expert reacts to is in view.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.utils.events import event_line

# Pinch point relative to the T's origin: behind it along the stem axis, and
# above it. Projected through the wrist camera in kitchen1, every T start within
# 2 cm and 10 deg spans image rows 0.43-0.66 and the goal 0.25-0.32. The gripper
# covers rows below about 0.70.
VIEW_BEHIND_M = 0.13
VIEW_ABOVE_M = 0.12
SOLVE_STEP_M = 0.02
SOLVE_MAX_STEPS = 200
SOLVE_TOL_M = 5e-4
SOLVE_TOL_RAD = 2e-3


def solve_hand(model, joints: np.ndarray, base: np.ndarray, pinch: np.ndarray, yaw: float) -> np.ndarray:
    """Joints that put the pinch point at ``pinch``, fingers down, hand Y along world yaw ``yaw``.

    Walks there in small steps with the controller's own inverse kinematics.
    """
    from sensor_sim.robots.franka.control import hand_pose
    from sensor_sim.sim.fake import limit_translation, pinch_targets
    from sensor_sim.tasks.place_t.expert import align_command, flush_error, pinch_world

    joints = np.asarray(joints, dtype=np.float64).reshape(7).copy()
    pinch = np.asarray(pinch, dtype=np.float64).reshape(3)
    for _ in range(SOLVE_MAX_STEPS):
        hand = hand_pose(model, joints, base)
        error = pinch - pinch_world(hand)
        turn = flush_error(hand, yaw)
        tilted = float(-hand[2, 2]) < np.cos(SOLVE_TOL_RAD * 5)
        if float(np.linalg.norm(error)) < SOLVE_TOL_M and abs(turn) < SOLVE_TOL_RAD and not tilted:
            return joints
        command = np.array([*limit_translation(error, SOLVE_STEP_M), align_command(hand, yaw), 0.0])
        joints = pinch_targets(model, joints, base, command)
    raise ClosedLoopError(
        f"reason=start_pose_unreachable error_m={float(np.linalg.norm(error)):.4f} yaw_error_rad={turn:.3f}"
    )


def view_joints(model, joints: np.ndarray, base: np.ndarray, t_position: np.ndarray, t_yaw: float) -> np.ndarray:
    """The view pose for a T at ``t_position`` with yaw ``t_yaw``, solved from ``joints``.

    A Blender arm can be matched with a twisted wrist, and the solver then stops at a joint limit.
    It falls back to ``NATURAL_POSES``, so the recorded pose only has to be close in the usual case.
    """
    from sensor_sim.robots.franka.placement import NATURAL_POSES
    from sensor_sim.tasks.place_t.geometry import stem_axis_world

    pinch = np.asarray(t_position, dtype=np.float64).reshape(3).copy()
    pinch[:2] -= np.asarray(stem_axis_world(float(t_yaw)), dtype=np.float64) * VIEW_BEHIND_M
    pinch[2] += VIEW_ABOVE_M
    try:
        return solve_hand(model, joints, base, pinch, float(t_yaw))
    except ClosedLoopError as error:
        recorded_error = error
    for index, pose in enumerate(NATURAL_POSES):
        try:
            solved = solve_hand(model, np.asarray(pose), base, pinch, float(t_yaw))
        except ClosedLoopError:
            continue
        event_line("start_pose_from_natural", pose=index)
        return solved
    raise recorded_error


def jittered_joints(model, joints: np.ndarray, base: np.ndarray, seed: int, xyz_m: float, yaw_rad: float) -> np.ndarray:
    """``joints`` with the pinch moved uniformly within +-``xyz_m`` per axis and turned within +-``yaw_rad``.

    The stream is ``SeedSequence([seed, 2])``, separate from the T jitter's. With both limits zero
    the joints come back unchanged.
    """
    joints = np.asarray(joints, dtype=np.float64).reshape(7).copy()
    if xyz_m <= 0.0 and yaw_rad <= 0.0:
        return joints
    from sensor_sim.robots.franka.control import hand_pose
    from sensor_sim.tasks.place_t.expert import pinch_world

    draw = np.random.default_rng(np.random.SeedSequence([int(seed), 2])).uniform(-1.0, 1.0, size=4)
    hand = hand_pose(model, joints, base)
    yaw = float(np.arctan2(hand[1, 1], hand[0, 1]))
    return solve_hand(model, joints, base, pinch_world(hand) + draw[:3] * xyz_m, yaw + float(draw[3]) * yaw_rad)
