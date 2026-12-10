"""Rigid-transform helpers shared by the physics backends."""

from __future__ import annotations

import numpy as np


_ROTATION_TOLERANCE = 1e-6


class TransformError(ValueError):
    """A matrix is not a finite rigid 4x4 transform."""


def validate_rigid(matrix: object) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (4, 4) or not np.all(np.isfinite(array)):
        raise TransformError("reason=transform_shape")
    if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=_ROTATION_TOLERANCE):
        raise TransformError("reason=transform_row")
    rotation = array[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise TransformError("reason=transform_not_orthonormal")
    determinant = float(np.linalg.det(rotation))
    if abs(determinant - 1.0) > 1e-5:
        raise TransformError(f"reason=transform_reflection det={determinant}")
    scales = np.linalg.norm(rotation, axis=0)
    if not np.allclose(scales, 1.0, atol=1e-5):
        raise TransformError("reason=transform_scale")
    return array


def canonical_to_isaac_sim(matrix: np.ndarray) -> np.ndarray:
    """Pose in an Isaac stage whose up axis is Z and whose metersPerUnit is 1.

    This is not ``canonical_to_usd``. That helper targets a Y-up USD basis.
    ``MeshConverter`` sets the stage to Z-up meters. Applying the Y-up helper
    on top of that stage would move the asset. Callers must still read the
    stage up axis and stop if it is not Z.
    """
    return np.array(validate_rigid(matrix), copy=True)


def pose_wxyz(matrix: np.ndarray) -> tuple[list[float], list[float]]:
    """Return translation and a ``wxyz`` quaternion for ``write_root_pose_to_sim``."""
    rigid = canonical_to_isaac_sim(matrix)
    return [float(value) for value in rigid[:3, 3]], matrix_to_quat_wxyz(rigid)


def matrix_to_quat_wxyz(matrix: np.ndarray) -> list[float]:
    rotation = validate_rigid(matrix)[:3, :3]
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat = -quat
    return [float(value) for value in quat]
