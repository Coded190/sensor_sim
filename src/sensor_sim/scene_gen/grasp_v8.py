"""Measurements for the v8 scale, mount, and aperture checks.

These functions do not move the can or the robot. A reconstruction is exact
only when the recomputed waypoint matches the intended pose.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.contact_geometry import closest_on_mesh
from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def axis_extents(points: np.ndarray) -> list[float]:
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return [float(value) for value in (cloud.max(axis=0) - cloud.min(axis=0))]


def surface_deviation(points: np.ndarray, triangles: np.ndarray) -> dict:
    """Point-to-triangle distance. Nearest-vertex distance is not used."""
    query = closest_on_mesh(points, triangles, candidates=8)
    distance = np.asarray(query["euclidean_m"], dtype=np.float64)
    return {
        "count": int(distance.size),
        "max_m": float(distance.max()) if distance.size else None,
        "rms_m": float(np.sqrt(np.mean(distance ** 2))) if distance.size else None,
    }


def reconstruction_label(position_error_m: float, approach_error_deg: float) -> str:
    if position_error_m <= 0.001 and approach_error_deg <= 1.0:
        return "exact_replay"
    return "reconstructed_diagnostic"


def insertion_fits(projected_width_m: float, open_aperture_m: float, onset_m: float) -> dict:
    """Clearance is the pair onset plus 1 mm on each side. It is not a 5 mm substitute."""
    allowance = 2.0 * (float(onset_m) + 0.001)
    return {
        "projected_width_m": float(projected_width_m),
        "open_aperture_m": float(open_aperture_m),
        "required_clearance_m": allowance,
        "fits": bool(projected_width_m + allowance < open_aperture_m),
    }


def mount_root(face_center_base: np.ndarray, face_normal_base: np.ndarray, world_xy: np.ndarray, support_z_m: float) -> dict:
    """Place the mounting face on the support with its normal opposing world +Z.

    ``T_base_mount`` is the mounting frame expressed in the base frame.
    Robot-state quaternions stay wxyz.
    """
    normal = np.asarray(face_normal_base, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    up_base = -normal
    reference = np.array([1.0, 0.0, 0.0]) if abs(up_base[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    tangent = np.cross(up_base, reference)
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(up_base, tangent)
    rotation_base_mount = np.column_stack([tangent, bitangent, up_base])
    center = np.asarray(face_center_base, dtype=np.float64)
    base_mount = np.eye(4)
    base_mount[:3, :3] = rotation_base_mount
    base_mount[:3, 3] = center
    world_mount = np.eye(4)
    world_mount[:3, 3] = [float(world_xy[0]), float(world_xy[1]), float(support_z_m)]
    world_base = world_mount @ np.linalg.inv(base_mount)
    world_normal = world_base[:3, :3] @ normal
    return {
        "world_from_base": world_base,
        "base_from_mount": base_mount,
        "world_face_normal": world_normal.tolist(),
        "normal_opposes_support": bool(world_normal[2] < -0.99),
        "quaternion_wxyz": [float(value) for value in matrix_to_quat_wxyz(world_base)],
        "root_position_m": world_base[:3, 3].tolist(),
    }
