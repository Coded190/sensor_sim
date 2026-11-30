"""Exact pad-to-can surface measurements.

Euclidean distance, signed normal gap, and tangential miss are separate.
The signed gap is a local tangent-plane separation. It is not a penetration
depth when the surfaces intersect or the closest point is ambiguous.
"""

from __future__ import annotations

import numpy as np

OPPOSE_COS = float(np.cos(np.deg2rad(5.0)))


def closest_point_on_triangle(point: np.ndarray, triangle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest point on one triangle and its barycentric coordinates."""
    corner_a, corner_b, corner_c = np.asarray(triangle, dtype=np.float64)
    query = np.asarray(point, dtype=np.float64)
    ab = corner_b - corner_a
    ac = corner_c - corner_a
    ap = query - corner_a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return corner_a.copy(), np.array([1.0, 0.0, 0.0])
    bp = query - corner_b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return corner_b.copy(), np.array([0.0, 1.0, 0.0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        weight = d1 / (d1 - d3)
        return corner_a + weight * ab, np.array([1.0 - weight, weight, 0.0])
    cp = query - corner_c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return corner_c.copy(), np.array([0.0, 0.0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        weight = d2 / (d2 - d6)
        return corner_a + weight * ac, np.array([1.0 - weight, 0.0, weight])
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        weight = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return corner_b + weight * (corner_c - corner_b), np.array([0.0, 1.0 - weight, weight])
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return corner_a + ab * v + ac * w, np.array([1.0 - v - w, v, w])


def closest_on_mesh(points: np.ndarray, triangles: np.ndarray, *, candidates: int = 12) -> dict:
    """Exact closest point among nearby triangles. The centroid tree only selects candidates."""
    from scipy.spatial import cKDTree

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    centroids = faces.mean(axis=1)
    tree = cKDTree(centroids)
    count = min(int(candidates), faces.shape[0])
    _, indexes = tree.query(cloud, k=count)
    indexes = np.atleast_2d(indexes)
    chosen = np.zeros((cloud.shape[0], 3))
    barycentric = np.zeros((cloud.shape[0], 3))
    triangle_index = np.zeros(cloud.shape[0], dtype=np.int64)
    distance = np.zeros(cloud.shape[0])
    for row, point in enumerate(cloud):
        best = None
        for face_index in np.atleast_1d(indexes[row]):
            surface, weights = closest_point_on_triangle(point, faces[int(face_index)])
            gap = float(np.linalg.norm(surface - point))
            if best is None or gap < best[0]:
                best = (gap, surface, weights, int(face_index))
        distance[row], chosen[row], barycentric[row], triangle_index[row] = best
    return {"points": chosen, "barycentric": barycentric, "triangle_index": triangle_index, "euclidean_m": distance}


def triangle_frame(triangles: np.ndarray) -> dict:
    faces = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    edges = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    length = np.linalg.norm(edges, axis=1)
    normals = edges / np.maximum(length[:, None], 1e-12)
    return {"normals": normals, "area_m2": 0.5 * length}


def exposed_normal(triangles: np.ndarray, *, toward=None) -> dict:
    """Area-weighted normal of the supplied triangles. Those triangles must already be the exposed set."""
    frame = triangle_frame(triangles)
    weights = frame["area_m2"]
    if float(weights.sum()) <= 0.0:
        return {"normal": [0.0, 0.0, 0.0], "area_m2": 0.0, "variation_deg": 180.0, "consistent": False}
    axis = (frame["normals"] * weights[:, None]).sum(axis=0)
    length = float(np.linalg.norm(axis))
    normal = axis / max(length, 1e-12)
    if toward is not None and float(np.dot(normal, np.asarray(toward, dtype=np.float64))) < 0.0:
        normal = -normal
    cosine = np.clip(frame["normals"] @ normal, -1.0, 1.0)
    variation = float(np.degrees(np.arccos(np.min(np.abs(cosine)))))
    return {
        "normal": normal.tolist(),
        "area_m2": float(weights.sum()),
        "variation_deg": variation,
        "consistent": bool(variation <= 25.0 and float(weights.sum()) >= 1e-6),
    }


def surface_separation(pad_points: np.ndarray, pad_normal, can_triangles: np.ndarray) -> dict:
    """Separate Euclidean distance, signed normal gap, and tangential miss."""
    normal = np.asarray(pad_normal, dtype=np.float64)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    query = closest_on_mesh(pad_points, can_triangles)
    local = int(np.argmin(query["euclidean_m"]))
    delta = query["points"][local] - np.asarray(pad_points, dtype=np.float64).reshape(-1, 3)[local]
    signed = float(np.dot(delta, normal))
    tangential = float(np.linalg.norm(delta - signed * normal))
    face = np.asarray(can_triangles, dtype=np.float64).reshape(-1, 3, 3)[int(query["triangle_index"][local])]
    can_normal = triangle_frame(face[None, :, :])["normals"][0]
    if float(np.dot(can_normal, normal)) > 0.0:
        can_normal = -can_normal
    oppose = float(np.dot(normal, can_normal)) <= -OPPOSE_COS
    return {
        "euclidean_m": float(query["euclidean_m"][local]),
        "signed_normal_gap_m": signed,
        "tangential_miss_m": tangential,
        "pad_normal": normal.tolist(),
        "can_normal": can_normal.tolist(),
        "can_triangle": int(query["triangle_index"][local]),
        "barycentric": query["barycentric"][local].tolist(),
        "normals_oppose": oppose,
        "tangent_plane_valid": bool(oppose and tangential <= 0.005),
    }


def inner_margin_limits(lower, upper, margin: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Inner 80 percent when margin is 0.10 at each end."""
    low = np.asarray(lower[:5], dtype=np.float64)
    high = np.asarray(upper[:5], dtype=np.float64)
    span = high - low
    return low + margin * span, high - margin * span


def minimum_arm_margin(joints, lower, upper) -> float:
    low = np.asarray(lower[:5], dtype=np.float64)
    high = np.asarray(upper[:5], dtype=np.float64)
    position = np.asarray(joints[:5], dtype=np.float64)
    span = np.maximum(high - low, 1e-12)
    return float(np.min(np.minimum(position - low, high - position) / span))


def deterministic_arm_samples(count: int, lower, upper, seed: int = 5) -> dict:
    """Exactly ``count`` samples. Sobol base-2 when count is a power of two, otherwise scrambled Halton."""
    low = np.asarray(lower[:5], dtype=np.float64)
    high = np.asarray(upper[:5], dtype=np.float64)
    generator = "halton"
    unit = None
    if count > 0 and (count & (count - 1)) == 0:
        try:
            from scipy.stats.qmc import Sobol

            unit = Sobol(d=5, scramble=True, seed=int(seed)).random_base2(int(np.log2(count)))
            generator = "sobol"
        except Exception:
            unit = None
    if unit is None:
        unit = _halton(count, seed)
        generator = "halton"
    samples = low + unit * (high - low)
    return {"generator": generator, "seed": int(seed), "count": int(samples.shape[0]), "lower": low.tolist(), "upper": high.tolist(), "samples": samples}


def _halton(count: int, seed: int) -> np.ndarray:
    primes = (2, 3, 5, 7, 11)
    rows = []
    for index in range(1, count + 1):
        point = []
        for prime in primes:
            value = 0.0
            fraction = 1.0 / prime
            number = index + int(seed)
            while number > 0:
                value += fraction * (number % prime)
                number //= prime
                fraction /= prime
            point.append(value)
        rows.append(point)
    return np.asarray(rows, dtype=np.float64)


def axis_agreement(principal: np.ndarray, source_axis: np.ndarray) -> dict:
    left = np.asarray(principal, dtype=np.float64)
    right = np.asarray(source_axis, dtype=np.float64)
    left = left / max(float(np.linalg.norm(left)), 1e-12)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    cosine = float(np.clip(abs(np.dot(left, right)), 0.0, 1.0))
    return {"angle_deg": float(np.degrees(np.arccos(cosine))), "aligned": bool(np.degrees(np.arccos(cosine)) <= 15.0)}


def point_over_polygon(point_xy, polygon) -> bool:
    """Even-odd test. A point outside the support polygon is not on the tabletop."""
    xy = np.asarray(point_xy, dtype=np.float64)
    ring = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    inside = False
    j = ring.shape[0] - 1
    for i in range(ring.shape[0]):
        yi, yj = ring[i, 1], ring[j, 1]
        xi, xj = ring[i, 0], ring[j, 0]
        if (yi > xy[1]) != (yj > xy[1]):
            edge = (xj - xi) * (xy[1] - yi) / (yj - yi + 1e-15) + xi
            if xy[0] < edge:
                inside = not inside
        j = i
    return bool(inside)


def table_pair_state(distance_m: float, *, over_support: bool, below_support_m: float, onset_m: float, loaded: bool, intersects: bool) -> str:
    """Unsigned distance is not penetration. Intersection and a point inside the tabletop solid are separate."""
    if loaded:
        return "loaded_contact"
    if intersects or (over_support and below_support_m > 0.0005):
        return "penetration" if below_support_m > 0.001 or intersects else "geometric_contact"
    if distance_m <= 0.0005:
        return "geometric_contact"
    if distance_m <= onset_m:
        return "proximity"
    return "clear"


def aperture_identity(aperture_m: float, width_m: float, fixed_clearance_m: float, moving_clearance_m: float) -> dict:
    residual = float(aperture_m - (width_m + fixed_clearance_m + moving_clearance_m))
    return {"residual_m": residual, "consistent": bool(abs(residual) <= 0.001)}
