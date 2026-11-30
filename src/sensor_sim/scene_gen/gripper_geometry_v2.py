"""Collision-surface pad regions and aperture measurements.

The older helpers in ``gripper_geometry`` stay available for the historical
preflight. New qualification uses this module. A pad is the inner collision
surface that faces the other jaw. It is not a fraction of the link length.

Lengths are meters. A closing axis is a unit vector. ``pinch_center`` is the
midpoint of the two inner surfaces at one jaw pose. ``tool_frame`` is stored
separately because that midpoint moves with the gripper joint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError("reason=direction_degenerate")
    return value / norm


def projected_width(vertices: np.ndarray, direction: np.ndarray) -> float:
    """``max(v·d) - min(v·d)`` for a unit direction ``d``."""
    cloud = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    axis = _unit(direction)
    projection = cloud @ axis
    return float(projection.max() - projection.min())


def projected_interval(points: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    projection = cloud @ _unit(direction)
    return float(projection.min()), float(projection.max())


@dataclass(frozen=True)
class PadRegion:
    """Inner pad in the frame of the points used to build it.

    ``normal`` points toward the opposing jaw. A point is inside when it lies
    in the tangent bounds of the inner surface and within ``thickness_m`` of
    that surface plane.
    """

    origin_m: np.ndarray
    normal: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    u_min_m: float
    u_max_m: float
    v_min_m: float
    v_max_m: float
    thickness_m: float
    point_count: int

    def as_dict(self) -> dict:
        return {
            "origin_m": self.origin_m.tolist(),
            "normal": self.normal.tolist(),
            "tangent_u": self.tangent_u.tolist(),
            "tangent_v": self.tangent_v.tolist(),
            "u_min_m": self.u_min_m,
            "u_max_m": self.u_max_m,
            "v_min_m": self.v_min_m,
            "v_max_m": self.v_max_m,
            "thickness_m": self.thickness_m,
            "width_u_m": self.u_max_m - self.u_min_m,
            "width_v_m": self.v_max_m - self.v_min_m,
            "point_count": self.point_count,
        }


def define_pad(points: np.ndarray, normals: np.ndarray, opposing_origin: np.ndarray, plane_band_m: float = 0.0015) -> PadRegion:
    """Build a pad from collision points whose normals face ``opposing_origin``.

    Raises ``ValueError`` with ``reason=pad_surface_ambiguous`` when the facing
    set has fewer than three points or does not lie near one plane.
    """
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    normal_cloud = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] != normal_cloud.shape[0] or cloud.shape[0] < 3:
        raise ValueError("reason=pad_surface_ambiguous")
    target = np.asarray(opposing_origin, dtype=np.float64).reshape(3)
    toward = target - cloud
    lengths = np.linalg.norm(toward, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError("reason=pad_surface_ambiguous")
    toward = toward / lengths[:, None]
    normal_lengths = np.linalg.norm(normal_cloud, axis=1)
    if np.any(normal_lengths < 1e-9):
        raise ValueError("reason=pad_surface_ambiguous")
    unit_normals = normal_cloud / normal_lengths[:, None]
    facing = np.flatnonzero(np.sum(unit_normals * toward, axis=1) >= 0.5)
    if facing.size < 3:
        raise ValueError("reason=pad_surface_ambiguous")
    selected = cloud[facing]
    selected_normals = unit_normals[facing]
    mean_normal = _unit(selected_normals.mean(axis=0))
    if float(mean_normal @ (target - selected.mean(axis=0))) < 0.0:
        mean_normal = -mean_normal
    origin = selected.mean(axis=0)
    deviation = np.abs((selected - origin) @ mean_normal)
    if float(deviation.max()) > plane_band_m:
        raise ValueError("reason=pad_surface_ambiguous")
    reference = np.array([1.0, 0.0, 0.0]) if abs(float(mean_normal[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    tangent_u = _unit(np.cross(mean_normal, reference))
    tangent_v = _unit(np.cross(mean_normal, tangent_u))
    local_u = (selected - origin) @ tangent_u
    local_v = (selected - origin) @ tangent_v
    return PadRegion(
        origin_m=origin,
        normal=mean_normal,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        u_min_m=float(local_u.min()),
        u_max_m=float(local_u.max()),
        v_min_m=float(local_v.min()),
        v_max_m=float(local_v.max()),
        thickness_m=max(float(deviation.max()), 1.0e-6),
        point_count=int(facing.size),
    )


def point_in_pad(point: np.ndarray, region: PadRegion) -> bool:
    delta = np.asarray(point, dtype=np.float64).reshape(3) - region.origin_m
    along_normal = float(delta @ region.normal)
    if abs(along_normal) > region.thickness_m + 1.0e-9:
        return False
    local_u = float(delta @ region.tangent_u)
    local_v = float(delta @ region.tangent_v)
    return region.u_min_m - 1.0e-9 <= local_u <= region.u_max_m + 1.0e-9 and region.v_min_m - 1.0e-9 <= local_v <= region.v_max_m + 1.0e-9


def transform_pad(region: PadRegion, rotation: np.ndarray, translation: np.ndarray) -> PadRegion:
    """Apply a rigid transform. Tangent bounds stay in the rotated pad frame."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    shift = np.asarray(translation, dtype=np.float64).reshape(3)
    return PadRegion(
        origin_m=matrix @ region.origin_m + shift,
        normal=_unit(matrix @ region.normal),
        tangent_u=_unit(matrix @ region.tangent_u),
        tangent_v=_unit(matrix @ region.tangent_v),
        u_min_m=region.u_min_m,
        u_max_m=region.u_max_m,
        v_min_m=region.v_min_m,
        v_max_m=region.v_max_m,
        thickness_m=region.thickness_m,
        point_count=region.point_count,
    )


def transform_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    shift = np.asarray(translation, dtype=np.float64).reshape(3)
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (matrix @ cloud.T).T + shift


def pads_overlap(fixed: PadRegion, moving: PadRegion) -> bool:
    samples = []
    for region in (fixed, moving):
        samples.append(region.origin_m)
        samples.append(region.origin_m + region.tangent_u * region.u_min_m)
        samples.append(region.origin_m + region.tangent_u * region.u_max_m)
        samples.append(region.origin_m + region.tangent_v * region.v_min_m)
        samples.append(region.origin_m + region.tangent_v * region.v_max_m)
    other = (moving, fixed)
    return any(point_in_pad(point, other[index // 5]) for index, point in enumerate(samples))


def normals_face_each_other(fixed: PadRegion, moving: PadRegion) -> bool:
    return float(fixed.normal @ moving.normal) < -0.5 and float(fixed.normal @ (moving.origin_m - fixed.origin_m)) > 0.0


def orthogonal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = _unit(direction)
    reference = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = _unit(np.cross(axis, reference))
    second = _unit(np.cross(axis, first))
    return first, second


def orthogonal_overlap(fixed_points: np.ndarray, moving_points: np.ndarray, closing_axis: np.ndarray) -> dict:
    """Overlap of the two point sets in the plane perpendicular to the closing axis."""
    first, second = orthogonal_basis(closing_axis)
    fixed = np.asarray(fixed_points, dtype=np.float64).reshape(-1, 3)
    moving = np.asarray(moving_points, dtype=np.float64).reshape(-1, 3)
    result = {}
    overlaps = []
    for name, axis in (("u", first), ("v", second)):
        fixed_interval = projected_interval(fixed, axis)
        moving_interval = projected_interval(moving, axis)
        overlap = min(fixed_interval[1], moving_interval[1]) - max(fixed_interval[0], moving_interval[0])
        result[f"fixed_{name}_m"] = list(fixed_interval)
        result[f"moving_{name}_m"] = list(moving_interval)
        result[f"overlap_{name}_m"] = float(overlap)
        overlaps.append(overlap > 0.0)
    result["pads_oppose"] = bool(all(overlaps))
    return result


def closest_distance(fixed_points: np.ndarray, moving_points: np.ndarray, sample: int = 400) -> float:
    fixed = np.asarray(fixed_points, dtype=np.float64).reshape(-1, 3)
    moving = np.asarray(moving_points, dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(0)
    fixed_choice = fixed[rng.choice(len(fixed), size=min(sample, len(fixed)), replace=False)]
    moving_choice = moving[rng.choice(len(moving), size=min(sample, len(moving)), replace=False)]
    distance = np.linalg.norm(fixed_choice[:, None, :] - moving_choice[None, :, :], axis=2)
    return float(distance.min())


def aperture_measurement(fixed_points: np.ndarray, moving_points: np.ndarray, closing_axis: np.ndarray) -> dict:
    """Signed gap between facing intervals, plus closest distance and orthogonal overlap.

    The signed gap is ``min(moving·d) - max(fixed·d)`` after ``d`` is oriented from
    the fixed cloud toward the moving cloud. A positive gap means the projected
    intervals do not overlap. Interval separation alone does not mean the pads
    oppose each other; ``orthogonal.pads_oppose`` records that check.
    """
    axis = _unit(closing_axis)
    fixed = np.asarray(fixed_points, dtype=np.float64).reshape(-1, 3)
    moving = np.asarray(moving_points, dtype=np.float64).reshape(-1, 3)
    if float((moving.mean(axis=0) - fixed.mean(axis=0)) @ axis) < 0.0:
        axis = -axis
    fixed_interval = projected_interval(fixed, axis)
    moving_interval = projected_interval(moving, axis)
    return {
        "closing_axis": axis.tolist(),
        "fixed_interval_m": list(fixed_interval),
        "moving_interval_m": list(moving_interval),
        "signed_gap_m": float(moving_interval[0] - fixed_interval[1]),
        "closest_distance_m": closest_distance(fixed, moving),
        "orthogonal": orthogonal_overlap(fixed, moving, axis),
        "pinch_center_m": (0.5 * (fixed.mean(axis=0) + moving.mean(axis=0))).tolist(),
    }


def facing_face_ids(vertices: np.ndarray, faces: np.ndarray, opposing_direction: np.ndarray, min_alignment: float = 0.5) -> np.ndarray:
    """Face indices whose area-weighted normal points along ``opposing_direction``.

    The result is empty when no face meets ``min_alignment``. Callers must not
    replace that empty result with a vertex percentile.
    """
    cloud = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    direction = _unit(opposing_direction)
    edges_u = cloud[triangles[:, 1]] - cloud[triangles[:, 0]]
    edges_v = cloud[triangles[:, 2]] - cloud[triangles[:, 0]]
    normals = np.cross(edges_u, edges_v)
    area = np.linalg.norm(normals, axis=1)
    valid = area > 1e-12
    alignment = np.full(triangles.shape[0], -np.inf)
    alignment[valid] = (normals[valid] / area[valid, None]) @ direction
    return np.flatnonzero(alignment >= min_alignment)


def hull_fill(vertices: np.ndarray) -> dict:
    """How far source vertices sit inside their own convex hull.

    A vertex on the hull has depth near zero. A larger ``max_depth_m`` means the
    hull spans a concave pocket of the source mesh. This does not modify the mesh.
    """
    cloud = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] < 4:
        raise ValueError("reason=hull_too_few_points")
    hull = ConvexHull(cloud)
    equations = np.asarray(hull.equations, dtype=np.float64)
    depth = -(cloud @ equations[:, :3].T + equations[:, 3])
    inside = depth.max(axis=1)
    return {
        "vertex_count": int(cloud.shape[0]),
        "hull_vertex_count": int(len(hull.vertices)),
        "hull_volume_m3": float(hull.volume),
        "max_depth_m": float(inside.max()),
        "p95_depth_m": float(np.quantile(inside, 0.95)),
        "fills_concavity": bool(float(inside.max()) > 0.001),
    }


def support_pose(vertices: np.ndarray, rotation: np.ndarray, support_z: float, support_normal: np.ndarray | None = None) -> dict:
    """Rotate vertices about the origin and rest the lowest point on ``support_z``.

    ``support_normal`` defaults to world +Z. Penetration is a negative gap between
    the lowest vertex and the plane after the rest shift. Floating is a positive
    gap. The returned pose has zero gap by construction. Unstable means the
    support footprint covers less than 5 mm in either horizontal direction.
    """
    normal = _unit(np.array([0.0, 0.0, 1.0]) if support_normal is None else support_normal)
    rotated = transform_points(vertices, rotation, np.zeros(3))
    height = rotated @ normal
    lowest = float(height.min())
    shift = normal * (float(support_z) - lowest)
    placed = rotated + shift
    contact = placed[height <= lowest + 0.001]
    contact_horizontal = contact - np.outer(contact @ normal, normal)
    extent = contact_horizontal.max(axis=0) - contact_horizontal.min(axis=0)
    span = float(np.linalg.norm(extent))
    footprint_extents = np.sort(np.linalg.norm(contact_horizontal - contact_horizontal.mean(axis=0), axis=1))
    stable = bool(contact.shape[0] >= 3 and span >= 0.005)
    return {
        "translation_m": shift.tolist(),
        "lowest_before_shift_m": lowest,
        "support_gap_m": 0.0,
        "contact_vertex_count": int(contact.shape[0]),
        "footprint_span_m": span,
        "stable": stable,
        "placed_min_m": placed.min(axis=0).tolist(),
        "placed_max_m": placed.max(axis=0).tolist(),
        "horizontal_extent_m": extent.tolist(),
        "points": placed,
        "footprint_radius_p95_m": float(footprint_extents[min(len(footprint_extents) - 1, int(0.95 * (len(footprint_extents) - 1)))]),
    }
