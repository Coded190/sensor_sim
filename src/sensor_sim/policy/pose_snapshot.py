"""Pose handed from Isaac to Mitsuba for one physics step.

Link matrices are column-vector, the same convention as
``robot_kinematics.link_transforms``: ``p_world = T @ p_link``. They are not
USD row-vector matrices, so Mitsuba must not transpose them again.

The wrist lens is the SO-101 hex-nut mount, expressed in ``gripper_link``.
That frame matches the MuJoCo gripper body: the fingers run along -Z and the
camera sits on +Y, outside the jaws. The MuJoCo camera quaternion
``(w, x, y, z) = (0.97616, -0.21706, 0, 0)`` is a -25.1 degree rotation about
gripper X, and the camera looks along its local -Z. The film is 16:9 and the
horizontal field is the OV2710 3.6 mm lens. Frame 1 puts the T on that optical
axis, 3 cm above the floor. It then moves 8 cm along the room camera's
horizontal forward. The plate is aluminum, tilted 60 degrees, because a
face-on conductor reflects unpolarized light.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, RobotModel

ARM_BASE_M = (14.16840963694131, 6.6903628092975325, 0.13645675778388977)
ROOM_ORIGIN_M = (14.180025100708008, 5.290410995483398, 0.7741368412971497)
ROOM_FORWARD = (-0.008156291209161282, 0.9830356240272522, -0.183233380317688)
ROOM_UP = (-0.001520243240520358, 0.1832270622253418, 0.9830694198608398)
# Lens of the hex-nut 32x32 mount, metres in the gripper body (ICL-so101).
WRIST_LENS_M = (0.0025, 0.06157, -0.01877)
WRIST_LENS_QUAT_WXYZ = (0.97616, -0.21706, 0.0, 0.0)
WRIST_FOCAL_M = 0.0036
WRIST_SENSOR_M = (0.00576, 0.00324)
WRIST_FOV_DEG = math.degrees(2.0 * math.atan((WRIST_SENSOR_M[0] / 2.0) / WRIST_FOCAL_M))
WRIST_WIDTH = 512
WRIST_HEIGHT = 288
T_START_M = 0.08
T_TRAVEL_M = 0.08
T_LIFT_M = 0.03
FRAME_COUNT = 8
PHYSICS_HZ = 120.0
INITIAL_JOINTS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 1.57,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


class PoseSnapshotError(ValueError):
    """The snapshot is missing a field the Mitsuba step reads."""


def base_matrix(position: tuple[float, float, float] = ARM_BASE_M) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = position
    return matrix


def _lens_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offset, look, and image-up in the gripper frame. Look is MuJoCo camera -Z."""
    rotation = _quat_wxyz_matrix(WRIST_LENS_QUAT_WXYZ)
    offset = np.array(WRIST_LENS_M, dtype=np.float64)
    look = rotation @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    up = rotation @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return offset, look / np.linalg.norm(look), up / np.linalg.norm(up)


def wrist_camera(model: RobotModel, link_matrices: dict[str, np.ndarray]) -> dict:
    """Official hex-nut lens in ``gripper_link``, then the world frame."""
    if "gripper_link" not in model.links:
        raise PoseSnapshotError("reason=snapshot_missing_field fields=['gripper_link']")
    gripper = np.asarray(link_matrices["gripper_link"], dtype=np.float64)
    offset, look, up = _lens_axes()
    origin = gripper[:3, :3] @ offset + gripper[:3, 3]
    forward = gripper[:3, :3] @ look
    image_up = gripper[:3, :3] @ up
    forward = forward / np.linalg.norm(forward)
    image_up = image_up / np.linalg.norm(image_up)
    pitch = math.degrees(2.0 * math.atan2(WRIST_LENS_QUAT_WXYZ[1], WRIST_LENS_QUAT_WXYZ[0]))
    print(
        f"event=wrist_camera offset_m={[round(float(v), 5) for v in offset]} "
        f"pitch_deg={pitch:.4g} fov_deg={WRIST_FOV_DEG:.4g} film={WRIST_WIDTH}x{WRIST_HEIGHT}",
        flush=True,
    )
    return {
        "origin_m": origin.tolist(),
        "target_m": (origin + forward).tolist(),
        "up": image_up.tolist(),
        "fov_deg": WRIST_FOV_DEG,
        "width": WRIST_WIDTH,
        "height": WRIST_HEIGHT,
    }


def t_matrix(model: RobotModel, link_matrices: dict[str, np.ndarray], frame_index: int) -> np.ndarray:
    """Floor pose of the T. Frame 1 is on the wrist optical axis. Frame 8 is 8 cm further."""
    if frame_index < 1 or frame_index > FRAME_COUNT:
        raise PoseSnapshotError(f"reason=frame_index index={frame_index}")
    gripper = np.asarray(link_matrices["gripper_link"], dtype=np.float64)
    offset, look, _up = _lens_axes()
    camera = gripper[:3, :3] @ offset + gripper[:3, 3]
    approach = gripper[:3, :3] @ look
    approach = approach / np.linalg.norm(approach)
    floor_z = ARM_BASE_M[2]
    if abs(float(approach[2])) < 1e-4:
        origin = camera + T_START_M * approach
    else:
        distance = (floor_z - float(camera[2])) / float(approach[2])
        if distance < 0.02:
            distance = T_START_M
        origin = camera + distance * approach
    horizontal = np.array(ROOM_FORWARD, dtype=np.float64)
    horizontal[2] = 0.0
    horizontal = horizontal / np.linalg.norm(horizontal)
    origin = origin + ((frame_index - 1) / (FRAME_COUNT - 1) * T_TRAVEL_M) * horizontal
    origin[2] = floor_z + T_LIFT_M
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = horizontal
    matrix[:3, 2] = np.array([0.0, 0.0, 1.0])
    matrix[:3, 1] = np.cross(matrix[:3, 2], matrix[:3, 0])
    matrix[:3, 3] = origin
    return matrix


def build_snapshot_from_links(
    model: RobotModel,
    link_matrices: dict[str, np.ndarray],
    t_pose: np.ndarray,
    *,
    frame_index: int,
    physics_step: int,
    joints: dict[str, float],
) -> dict:
    """Snapshot from Isaac body poses. This path does not run URDF forward kinematics.

    ``t_pose`` is the rigid-body pose read back from ``/World/PolicyT``. The
    frame index does not slide the T.
    """
    missing_joints = [name for name in CONTROLLED_JOINTS if name not in joints]
    if missing_joints:
        raise PoseSnapshotError(f"reason=snapshot_missing_field fields={missing_joints}")
    missing_links = [name for name in model.links if name not in link_matrices]
    if missing_links:
        raise PoseSnapshotError(f"reason=link_missing fields={missing_links}")
    links = {name: np.asarray(link_matrices[name], dtype=np.float64) for name in model.links}
    snapshot = {
        "snapshot_id": f"frame-{int(frame_index):04d}-step-{int(physics_step)}",
        "physics_step": int(physics_step),
        "time_s": float(physics_step) / PHYSICS_HZ,
        "joint_positions": {name: float(joints[name]) for name in CONTROLLED_JOINTS},
        "link_matrices": {name: matrix.tolist() for name, matrix in links.items()},
        "t_matrix": np.asarray(t_pose, dtype=np.float64).tolist(),
        "room_camera": {
            "origin_m": list(ROOM_ORIGIN_M),
            "forward": list(ROOM_FORWARD),
            "up": list(ROOM_UP),
        },
        "wrist_camera": wrist_camera(model, links),
    }
    validate_snapshot(snapshot)
    return snapshot


def build_snapshot(model: RobotModel, frame_index: int, *, physics_step: int, joints: dict[str, float] | None = None) -> dict:
    """One snapshot. Static kitchen meshes are not included."""
    values = dict(INITIAL_JOINTS if joints is None else joints)
    missing = [name for name in CONTROLLED_JOINTS if name not in values]
    if missing:
        raise PoseSnapshotError(f"reason=snapshot_missing_field fields={missing}")
    links = model.link_transforms(values, base_matrix())
    snapshot = {
        "snapshot_id": f"frame-{frame_index:02d}-step-{physics_step}",
        "physics_step": int(physics_step),
        "time_s": float(physics_step) / PHYSICS_HZ,
        "joint_positions": {name: float(values[name]) for name in CONTROLLED_JOINTS},
        "link_matrices": {name: np.asarray(matrix, dtype=np.float64).tolist() for name, matrix in links.items()},
        "t_matrix": t_matrix(model, links, frame_index).tolist(),
        "room_camera": {
            "origin_m": list(ROOM_ORIGIN_M),
            "forward": list(ROOM_FORWARD),
            "up": list(ROOM_UP),
        },
        "wrist_camera": wrist_camera(model, links),
    }
    validate_snapshot(snapshot)
    return snapshot


def validate_snapshot(snapshot: dict) -> None:
    required = ("snapshot_id", "physics_step", "time_s", "joint_positions", "link_matrices", "t_matrix", "room_camera", "wrist_camera")
    missing = [key for key in required if key not in snapshot]
    if missing:
        raise PoseSnapshotError(f"reason=snapshot_missing_field fields={missing}")
    for name in CONTROLLED_JOINTS:
        if name not in snapshot["joint_positions"]:
            raise PoseSnapshotError(f"reason=snapshot_missing_field fields=['joint_positions.{name}']")
    if "gripper_link" not in snapshot["link_matrices"]:
        raise PoseSnapshotError("reason=snapshot_missing_field fields=['link_matrices.gripper_link']")
    matrix = np.asarray(snapshot["t_matrix"], dtype=np.float64)
    if matrix.shape != (4, 4):
        raise PoseSnapshotError("reason=snapshot_missing_field fields=['t_matrix']")
    for key in ("origin_m", "target_m", "up"):
        if key not in snapshot["wrist_camera"]:
            raise PoseSnapshotError(f"reason=snapshot_missing_field fields=['wrist_camera.{key}']")


def write_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")


def read_snapshot(path: Path) -> dict:
    snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_snapshot(snapshot)
    return snapshot


def _quat_wxyz_matrix(quat: tuple[float, float, float, float]) -> np.ndarray:
    """Rotation matrix for a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = (float(value) for value in quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


