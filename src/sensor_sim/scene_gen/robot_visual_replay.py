"""Compose robot visual transforms for an offline Mitsuba replay.

``canonical_to_mitsuba`` accepts a rigid matrix and, in this project, leaves a
valid Z-up meter transform unchanged. A visual scale is not rigid, so the scale
is applied in the visual frame after that conversion:

``T_mitsuba = canonical_to_mitsuba(T_world_link @ T_link_visual) @ S``

When the canonical map is the identity, this is the same product as
``T_world_link @ T_link_visual @ S``.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.scene_gen.scene_manifest import canonical_to_mitsuba


def scale_matrix(scale: list[float] | np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    values = np.asarray(scale, dtype=np.float64).reshape(3)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = values
    return matrix


def world_visual_transform(world_from_link: np.ndarray, link_from_visual: np.ndarray, scale: list[float] | np.ndarray) -> np.ndarray:
    return np.asarray(world_from_link, dtype=np.float64) @ np.asarray(link_from_visual, dtype=np.float64) @ scale_matrix(scale)


def mitsuba_visual_transform(world_from_link: np.ndarray, link_from_visual: np.ndarray, scale: list[float] | np.ndarray) -> np.ndarray:
    rigid = np.asarray(world_from_link, dtype=np.float64) @ np.asarray(link_from_visual, dtype=np.float64)
    return canonical_to_mitsuba(rigid) @ scale_matrix(scale)


def transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    homogeneous = np.array([point[0], point[1], point[2], 1.0], dtype=np.float64)
    return (np.asarray(matrix, dtype=np.float64) @ homogeneous)[:3]
