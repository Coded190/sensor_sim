"""Camera placement that keeps a world-space box inside the image.

The projection matches Mitsuba's ``look_at`` camera: +Z looks from the eye
toward the target, +Y is up, and the field of view is the horizontal angle.
"""

from __future__ import annotations

import numpy as np


def framing_camera(minimum, maximum, fov_deg: float = 40.0, width: int = 640, height: int = 480, margin: float = 0.85) -> dict:
    low = np.asarray(minimum, dtype=np.float64)
    high = np.asarray(maximum, dtype=np.float64)
    center = 0.5 * (low + high)
    corners = _corners(low, high)
    direction = np.array([0.55, -0.75, 0.45], dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    radius = 0.5 * float(np.linalg.norm(high - low))
    base = radius / max(np.sin(np.deg2rad(fov_deg) * 0.5), 1e-6)
    for scale in np.linspace(1.4, 8.0, 24):
        origin = center + direction * base * float(scale)
        if _inside(corners, origin, center, fov_deg, width, height, margin):
            return {
                "origin_m": origin.tolist(),
                "target_m": center.tolist(),
                "fov_deg": float(fov_deg),
                "fov_axis": "x",
                "width": int(width),
                "height": int(height),
                "corners_inside": True,
                "margin": float(margin),
            }
    raise ValueError("reason=frustum_does_not_contain_bounds")


def projected_box(corners, origin, target, fov_deg: float, width: int, height: int) -> dict:
    normalized = _normalized(np.asarray(corners, dtype=np.float64), np.asarray(origin, dtype=np.float64), np.asarray(target, dtype=np.float64), fov_deg, width, height)
    return {
        "normalized_xy": normalized.tolist(),
        "inside": bool(np.all(np.abs(normalized) <= 1.0)),
        "min_xy": normalized.min(axis=0).tolist(),
        "max_xy": normalized.max(axis=0).tolist(),
    }


def _corners(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.asarray([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=np.float64)


def _inside(corners, origin, target, fov_deg, width, height, margin) -> bool:
    normalized = _normalized(corners, origin, target, fov_deg, width, height)
    return bool(np.all(np.abs(normalized) <= margin))


def _normalized(corners, origin, target, fov_deg, width, height) -> np.ndarray:
    forward = target - origin
    forward = forward / np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, forward)
    if float(np.linalg.norm(right)) < 1e-8:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, forward)
    right = right / np.linalg.norm(right)
    camera_up = np.cross(forward, right)
    relative = corners - origin
    depth = relative @ forward
    if np.any(depth <= 1e-6):
        return np.full((len(corners), 2), 2.0)
    half_x = np.tan(np.deg2rad(fov_deg) * 0.5)
    half_y = half_x * (height / width)
    x_coord = (relative @ right) / depth / half_x
    y_coord = (relative @ camera_up) / depth / half_y
    return np.column_stack([x_coord, y_coord])
