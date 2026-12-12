"""Shared Franka place_t command.

``integrate_action`` is the one interpretation of the 5-vector. The fake
kinematic env and ``IsaacFrankaEnv`` both call it. The vector is a hand
delta in x, y, z, a yaw delta on ``panda_joint7``, and an absolute gripper
opening in ``[0, 1]``. ``1`` maps to the URDF finger limit, 0.04 m per finger.

The wrist snapshot is the ``panda_hand`` frame, not the T pose."""

from __future__ import annotations

import numpy as np

from sensor_sim.robots.franka.placement import fingertip_z, wrist_camera_world, wrist_offset
from sensor_sim.robots.franka.spec import PANDA_JOINTS, PANDA_URDF, link_transforms_ready
from sensor_sim.robots.kinematics import RobotModel, load_urdf
from sensor_sim.utils.events import event_line

FINGER_OPEN_M = 0.04


CONTACT_M = 0.08


WRIST_FOV_DEG = 77.3


WRIST_SIZE = 512


DEFAULT_JOINTS = np.array([0.0, -0.4, 0.0, -1.7, 0.0, 1.6, 0.7], dtype=np.float64)


_MODEL: RobotModel | None = None


_WRIST: dict | None = None


def panda_model() -> RobotModel:
    """The published Panda URDF, loaded once."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_urdf(PANDA_URDF)
        event_line("panda_urdf", path=str(PANDA_URDF), joints=",".join(PANDA_JOINTS))
    return _MODEL


def finger_targets(gripper_01: float) -> np.ndarray:
    """Two finger joints, meters. The policy value ``1`` is fully open."""
    width = float(np.clip(gripper_01, 0.0, 1.0)) * FINGER_OPEN_M
    return np.array([width, width], dtype=np.float64)


def gripper_from_finger(meters: float) -> float:
    """Policy opening in ``[0, 1]`` from one measured finger joint."""
    return float(np.clip(meters / FINGER_OPEN_M, 0.0, 1.0))


def _limits(model: RobotModel) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = [], []
    for name in PANDA_JOINTS:
        joint = model.joint(name)
        lower.append(-2.8 if joint.lower is None else float(joint.lower))
        upper.append(2.8 if joint.upper is None else float(joint.upper))
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def hand_pose(model: RobotModel, joints: np.ndarray, base: np.ndarray) -> np.ndarray:
    """``panda_hand`` in the world. Column-vector convention, ``p_world = T @ p_link``."""
    positions = {name: float(value) for name, value in zip(PANDA_JOINTS, np.asarray(joints).reshape(7), strict=True)}
    return link_transforms_ready(model, positions, np.asarray(base, dtype=np.float64))["panda_hand"]


def link_poses(model: RobotModel, joints: np.ndarray, base: np.ndarray) -> dict[str, np.ndarray]:
    positions = {name: float(value) for name, value in zip(PANDA_JOINTS, np.asarray(joints).reshape(7), strict=True)}
    return link_transforms_ready(model, positions, np.asarray(base, dtype=np.float64))


# The hand points its +Z (the fingers) straight down. Position-only IK let the
# kitchen1 hand drift from leaning 39 deg toward the goal to leaning 39 deg
# back over the T, so the descending fingers pried the T up instead of
# landing behind it. Each call turns the axis at most this far toward down.
TILT_STEP_RAD = 0.1


# A vertical hand needs more elbow bend than a tilted one. Flying kitchen1's
# start altitude with the hand forced down straightened the elbow to -0.27 rad
# and the solve stalled 92 mm short. Tilt fully while panda_joint4 is bent
# past ELBOW_TILT_FULL_RAD, hold the current axis past ELBOW_TILT_STOP_RAD.
ELBOW_TILT_FULL_RAD = -1.2


ELBOW_TILT_STOP_RAD = -0.9


def _toward_down(axis: np.ndarray, max_angle: float) -> np.ndarray:
    """Unit vector at most ``max_angle`` from ``axis`` on the arc to world -Z."""
    down = np.array([0.0, 0.0, -1.0])
    axis = axis / float(np.linalg.norm(axis))
    angle = float(np.arccos(np.clip(axis @ down, -1.0, 1.0)))
    if angle <= max_angle:
        return down
    side = down - (axis @ down) * axis
    norm = float(np.linalg.norm(side))
    if norm < 1e-9:
        side = np.cross(axis, np.array([1.0, 0.0, 0.0]))
        norm = float(np.linalg.norm(side))
    side /= norm
    return np.cos(max_angle) * axis + np.sin(max_angle) * side


def _tangent_basis(axis: np.ndarray) -> np.ndarray:
    """Two unit rows spanning the plane normal to ``axis``."""
    axis = axis / float(np.linalg.norm(axis))
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(axis, helper)
    first /= float(np.linalg.norm(first))
    return np.stack([first, np.cross(axis, first)])


def _damped_pinv(matrix: np.ndarray, damping: float = 1e-3) -> np.ndarray:
    rows = matrix.shape[0]
    return matrix.T @ np.linalg.inv(matrix @ matrix.T + damping * np.eye(rows))


def integrate_action(model: RobotModel, joints: np.ndarray, base: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Seven joint targets. The hand origin moves by ``action[:3]``.

    Position is the primary task. In its null space the hand +Z turns toward
    straight down by at most ``TILT_STEP_RAD``, less as the elbow opens, so
    the tilt never costs position. Yaw is applied after the solve, on ``panda_joint7``, whose axis
    is the hand +Z. Twelve damped least-squares steps seeded from ``joints``.
    """
    command = np.asarray(action, dtype=np.float64).reshape(5)
    current = np.asarray(joints, dtype=np.float64).reshape(7).copy()
    lower, upper = _limits(model)
    current = np.clip(current, lower + 1e-4, upper - 1e-4)
    start = hand_pose(model, current, base)
    target = start[:3, 3] + command[:3]
    bend = (ELBOW_TILT_STOP_RAD - float(current[3])) / (ELBOW_TILT_STOP_RAD - ELBOW_TILT_FULL_RAD)
    axis_target = _toward_down(start[:3, 2], TILT_STEP_RAD * float(np.clip(bend, 0.0, 1.0)))
    for _ in range(12):
        pose = hand_pose(model, current, base)
        position_error = target - pose[:3, 3]
        axis_error = axis_target - pose[:3, 2]
        if float(np.linalg.norm(position_error)) < 1e-4 and float(np.linalg.norm(axis_error)) < 1e-3:
            break
        position_jacobian = np.zeros((3, 7), dtype=np.float64)
        axis_jacobian = np.zeros((3, 7), dtype=np.float64)
        for index in range(7):
            step = np.zeros(7, dtype=np.float64)
            step[index] = 1e-4
            moved = hand_pose(model, np.clip(current + step, lower, upper), base)
            position_jacobian[:, index] = (moved[:3, 3] - pose[:3, 3]) / 1e-4
            axis_jacobian[:, index] = (moved[:3, 2] - pose[:3, 2]) / 1e-4
        position_pinv = _damped_pinv(position_jacobian)
        primary = position_pinv @ position_error
        null = np.eye(7) - position_pinv @ position_jacobian
        # A unit axis only moves in the plane normal to itself. Solving in all
        # three components amplified the null direction and the solve jumped.
        tangent = _tangent_basis(pose[:3, 2])
        tilt_jacobian = tangent @ axis_jacobian @ null
        tilt_error = tangent @ (axis_error - axis_jacobian @ primary)
        secondary = null @ _damped_pinv(tilt_jacobian, 1e-2) @ tilt_error
        current = np.clip(current + 0.5 * (primary + secondary), lower + 1e-4, upper - 1e-4)
    current[6] = float(np.clip(current[6] + command[3], lower[6] + 1e-4, upper[6] - 1e-4))
    return current


def kinematic_contact(
    hand: np.ndarray, t_position: np.ndarray, t_yaw: float, action: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fake-env contact. Isaac does not call this. The rigid body moves there.

    The T translates when the hand is within 8 cm in xy and the command
    pushes toward the T: fingers push, they do not pull. The delta is the
    commanded translation, the same numbers ``integrate_action`` consumed.
    In contact the fingers stick to the T, as they do in Isaac, so the hand's
    yaw step turns the T about the pinch. ``command[3]`` turns panda_joint7,
    whose axis points down, so the world yaw changes by ``-command[3]``.
    """
    command = np.asarray(action, dtype=np.float64).reshape(5)
    position = np.asarray(t_position, dtype=np.float64).copy()
    yaw = float(t_yaw)
    toward = position[:2] - np.asarray(hand, dtype=np.float64)[:2]
    pushing = float(np.linalg.norm(toward)) < 1e-9 or float(command[:2] @ toward) > 0.0
    near = float(np.linalg.norm(hand[:2] - position[:2])) < CONTACT_M
    if pushing and near:
        position[:2] = position[:2] + command[:2]
    if near and float(command[3]) != 0.0:
        turn = -float(command[3])
        cosine, sine = np.cos(turn), np.sin(turn)
        arm = position[:2] - np.asarray(hand, dtype=np.float64)[:2]
        position[:2] = np.asarray(hand, dtype=np.float64)[:2] + np.array(
            [cosine * arm[0] - sine * arm[1], sine * arm[0] + cosine * arm[1]]
        )
        yaw = yaw + turn
    return position, yaw


def _wrist() -> dict:
    global _WRIST
    if _WRIST is None:
        model = panda_model()
        _WRIST = wrist_offset(fingertip_z(model))
        event_line(
            "wrist_offset",
            parent="panda_hand",
            translation_m=_WRIST["translation_m"],
            pitch_deg=_WRIST["pitch_deg"],
        )
    return _WRIST


def mitsuba_snapshot(
    model: RobotModel, joints: np.ndarray, base: np.ndarray, t_position: np.ndarray, t_yaw: float
) -> dict:
    """Wrist camera on ``panda_hand`` and the link matrices ``apply_snapshot`` writes."""
    links = link_poses(model, joints, base)
    hand = links["panda_hand"]
    offset = _wrist()
    camera = wrist_camera_world(hand, np.asarray(offset["translation_m"], dtype=np.float64), float(offset["pitch_rad"]))
    origin = np.asarray(camera["origin_m"], dtype=np.float64)
    look = np.asarray(camera["look"], dtype=np.float64)
    t_matrix = np.eye(4, dtype=np.float64)
    cosine, sine = float(np.cos(t_yaw)), float(np.sin(t_yaw))
    t_matrix[0, 0], t_matrix[0, 1] = cosine, -sine
    t_matrix[1, 0], t_matrix[1, 1] = sine, cosine
    t_matrix[:3, 3] = np.asarray(t_position, dtype=np.float64)
    return {
        "wrist_camera": {
            "origin_m": origin.tolist(),
            "target_m": (origin + look).tolist(),
            "up": np.asarray(camera["up"], dtype=np.float64).tolist(),
            "fov_deg": WRIST_FOV_DEG,
            "width": WRIST_SIZE,
            "height": WRIST_SIZE,
        },
        "link_matrices": {name: np.asarray(matrix, dtype=np.float64).tolist() for name, matrix in links.items()},
        "t_matrix": t_matrix.tolist(),
        "hand_pose": np.asarray(hand, dtype=np.float64),
    }
