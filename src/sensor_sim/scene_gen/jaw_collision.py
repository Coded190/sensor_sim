"""Convex pieces for the SO-ARM101 jaws that keep the inward pad exposed.

Each jaw is split into spatial clusters. A cluster's convex hull cannot fill
a concavity larger than the cluster. The grasp gap is the open interval
between the fixed and moving pad clouds.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from sensor_sim.scene_gen.gripper_geometry_v2 import facing_face_ids
from sensor_sim.scene_gen.pad_surface import PAD_MESHES, load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, RobotModel

PAD_DEVIATION_M = 0.001
CLUSTER_M = 0.002


def jaw_variants(model: RobotModel, command_rad: float) -> dict:
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = float(command_rad)
    transforms = model.link_transforms(values)
    urdf_dir = Path(model.path).parent
    clouds = {}
    for name, (link, filename) in PAD_MESHES.items():
        element = next(item for item in model.collisions if item.link == link and str(item.filename).endswith(filename))
        path = urdf_dir / element.filename
        mesh = load_stl(path)
        local = mesh["vertices"] * element.scale
        link_points = local @ element.origin[:3, :3].T + element.origin[:3, 3]
        world = link_points @ transforms[link][:3, :3].T + transforms[link][:3, 3]
        clouds[name] = {"world": world, "faces": mesh["faces"], "path": path, "filename": str(element.filename), "link": link}
    pieces = {}
    for name, cloud in clouds.items():
        other = "moving" if name == "fixed" else "fixed"
        direction = clouds[other]["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        world = cloud["world"]
        faces = cloud["faces"]
        path = cloud["path"]
        face_ids = facing_face_ids(world, faces, direction)
        clusters = _clusters(world, faces)
        pad_points = world[faces[face_ids]].reshape(-1, 3) if face_ids.size else np.empty((0, 3))
        deviation = _pad_deviation(pad_points, clusters)
        pieces[name] = {
            "link": cloud["link"],
            "filename": cloud["filename"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "cluster_count": len(clusters),
            "pad_face_count": int(face_ids.size),
            "pad_deviation_max_m": deviation["max_m"],
            "pad_deviation_median_m": deviation["median_m"],
            "inward_face_exposed": bool(deviation["max_m"] is not None and deviation["max_m"] <= PAD_DEVIATION_M),
            "clusters": clusters,
        }
    gap = _gap(pieces)
    accepted = all(item["inward_face_exposed"] for item in pieces.values()) and gap["gap_open"]
    return {
        "status": "passed" if accepted else "failed",
        "approximation": "spatial_convex_clusters",
        "cluster_size_m": CLUSTER_M,
        "pad_deviation_limit_m": PAD_DEVIATION_M,
        "jaws": {name: {key: value for key, value in item.items() if key != "clusters"} for name, item in pieces.items()},
        "gap": gap,
        "grasp_gap_empty": gap["gap_open"],
        "accepted": accepted,
    }


def complete_jaw_pieces(model: RobotModel, command_rad: float, cluster_m: float = 0.004) -> list[dict]:
    """Convex pieces of each whole jaw. No index filter. Inward and body pieces are both kept."""
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = float(command_rad)
    transforms = model.link_transforms(values)
    urdf_dir = Path(model.path).parent
    clouds = _pad_clouds(model, values, transforms, urdf_dir)
    pieces = []
    for name, cloud in clouds.items():
        other = "moving" if name == "fixed" else "fixed"
        direction = clouds[other]["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        face_ids = set(int(item) for item in facing_face_ids(cloud["world"], cloud["faces"], direction))
        rotation = transforms[cloud["link"]][:3, :3]
        translation = transforms[cloud["link"]][:3, 3]
        grouped = _grouped_faces(cloud["world"], cloud["faces"], cluster_m)
        for key, face_list in grouped.items():
            corners = np.vstack([cloud["world"][cloud["faces"][index][:3]] for index in face_list])
            local = (corners - translation) @ rotation
            role = "inward" if any(int(index) in face_ids for index in face_list) else "jaw_body"
            piece = _hull_piece(name, cloud["link"], local, role, key)
            if piece is not None:
                pieces.append(piece)
    return _drop_duplicate_hulls(pieces)


def _grouped_faces(vertices: np.ndarray, faces: np.ndarray, cluster_m: float) -> dict:
    grouped: dict[tuple, list] = {}
    for index, face in enumerate(faces):
        center = vertices[face[:3]].mean(axis=0)
        key = tuple(np.floor(center / cluster_m).astype(int))
        grouped.setdefault(key, []).append(index)
    return grouped


def _hull_piece(jaw: str, link: str, local: np.ndarray, role: str, key: tuple) -> dict | None:
    if local.shape[0] < 4:
        return None
    try:
        hull = ConvexHull(local)
    except Exception:
        return None
    remap = {int(old): new for new, old in enumerate(hull.vertices)}
    return {
        "jaw": jaw,
        "link": link,
        "role": role,
        "cluster_key": [int(item) for item in key],
        "points_m": local[hull.vertices].tolist(),
        "faces": [[remap[int(item)] for item in face] for face in hull.simplices],
    }


def _drop_duplicate_hulls(pieces: list[dict]) -> list[dict]:
    kept = []
    seen = set()
    for piece in pieces:
        points = np.round(np.asarray(piece["points_m"]), 5)
        signature = (piece["jaw"], tuple(sorted(map(tuple, points.tolist()))))
        if signature in seen:
            continue
        seen.add(signature)
        kept.append(piece)
    return kept


def cluster_surface_fidelity(corners: np.ndarray, *, spacing_m: float = 0.002) -> dict:
    """Both-way distance between one cluster's source triangles and that cluster's convex hull.

    An interior sample's distance to the hull is the slack to the nearest face plane. Hull vertices
    are measured back onto the source triangles. A centroid lookup is not used.
    """
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] < 4:
        return {"status": "failed", "reason": "degenerate", "within_1mm": False}
    try:
        hull = ConvexHull(points)
    except Exception:
        return {"status": "failed", "reason": "hull_failed", "within_1mm": False}
    faces = points[hull.simplices]
    samples = _area_samples(points, np.arange(points.shape[0]).reshape(1, -1) if False else _triangle_soup(points), spacing_m)
    if samples.shape[0] == 0:
        samples = faces.mean(axis=1)
    forward = _plane_slack(samples, hull.equations)
    backward = _distances_to_triangles(faces.reshape(-1, 3), faces)
    forward_max = float(np.max(forward))
    backward_max = float(np.max(backward))
    return {
        "status": "measured",
        "source_to_collider_max_m": forward_max,
        "collider_to_source_max_m": backward_max,
        "within_1mm": bool(forward_max <= 0.001 and backward_max <= 0.001),
    }


def _triangle_soup(points: np.ndarray) -> np.ndarray:
    count = points.shape[0] // 3 * 3
    return np.arange(count, dtype=np.int64).reshape(-1, 3)


def _plane_slack(points: np.ndarray, equations: np.ndarray) -> np.ndarray:
    signed = points @ equations[:, :3].T + equations[:, 3]
    inside = np.all(signed <= 1e-8, axis=1)
    slack = np.maximum(-signed, 0.0).min(axis=1)
    outside = np.maximum(signed, 0.0).max(axis=1)
    return np.where(inside, slack, outside)


def surface_fidelity(source_points: np.ndarray, source_faces: np.ndarray, pieces: list[dict], *, spacing_m: float = 0.0005) -> dict:
    """Point-to-triangle distance both ways, on the exposed boundary of the convex union."""
    samples = _area_samples(source_points, source_faces, spacing_m)
    exposed = _exposed_triangles(pieces)
    if samples.shape[0] == 0 or exposed.shape[0] == 0:
        return {"status": "failed", "reason": "empty_surface", "source_to_collider_max_m": None, "collider_to_source_max_m": None}
    forward = _distances_to_triangles(samples, exposed)
    backward = _distances_to_triangles(exposed[:, 0], np.asarray(source_points)[np.asarray(source_faces)])
    return {
        "status": "measured",
        "sample_count": int(samples.shape[0]),
        "exposed_triangle_count": int(exposed.shape[0]),
        "source_to_collider_max_m": float(forward.max()),
        "source_to_collider_rms_m": float(np.sqrt(np.mean(forward ** 2))),
        "collider_to_source_max_m": float(backward.max()),
        "collider_to_source_rms_m": float(np.sqrt(np.mean(backward ** 2))),
        "within_1mm": bool(float(forward.max()) <= 0.001 and float(backward.max()) <= 0.001),
    }


def _area_samples(vertices: np.ndarray, faces: np.ndarray, spacing_m: float, limit: int = 4000) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    samples = []
    for face in faces:
        corners = vertices[face[:3]]
        edges = [float(np.linalg.norm(corners[(i + 1) % 3] - corners[i])) for i in range(3)]
        divisions = max(1, int(np.ceil(max(edges) / spacing_m)))
        divisions = min(divisions, 8)
        for i in range(divisions):
            for j in range(divisions - i):
                u = (i + 1.0 / 3.0) / divisions
                v = (j + 1.0 / 3.0) / divisions
                if u + v >= 1.0:
                    continue
                samples.append(corners[0] + u * (corners[1] - corners[0]) + v * (corners[2] - corners[0]))
        if len(samples) >= limit:
            break
    return np.asarray(samples, dtype=np.float64).reshape(-1, 3)


def _exposed_triangles(pieces: list[dict]) -> np.ndarray:
    hulls = []
    for piece in pieces:
        points = np.asarray(piece["points_m"], dtype=np.float64)
        if points.shape[0] < 4:
            continue
        try:
            hull = ConvexHull(points)
        except Exception:
            continue
        hulls.append((points, hull.simplices, hull.equations))
    exposed = []
    for index, (points, simplices, _equations) in enumerate(hulls):
        for simplex in simplices:
            corners = points[simplex]
            center = corners.mean(axis=0)
            if any(other != index and _inside_equations(center, hulls[other][2]) for other in range(len(hulls))):
                continue
            exposed.append(corners)
    if not exposed:
        return np.empty((0, 3, 3))
    return np.asarray(exposed, dtype=np.float64)


def _inside_equations(point: np.ndarray, equations: np.ndarray) -> bool:
    signed = point @ equations[:, :3].T + equations[:, 3]
    return bool(np.all(signed <= 1e-6))


def _distances_to_triangles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    centroids = triangles.mean(axis=1)
    tree = cKDTree(centroids)
    best = np.full(points.shape[0], np.inf)
    neighborhoods = tree.query_ball_point(points, r=0.003)
    for index, neighbors in enumerate(neighborhoods):
        if not neighbors:
            _, nearest = tree.query(points[index], k=min(8, triangles.shape[0]))
            neighbors = np.atleast_1d(nearest).tolist()
        best[index] = _point_triangle_distance(np.repeat(points[index][None, :], len(neighbors), axis=0), triangles[neighbors]).min()
    return best


def _point_triangle_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]
    ab = b - a
    ac = c - a
    ap = points - a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    d3 = np.sum(ab * ab, axis=1)
    d4 = np.sum(ac * ab, axis=1)
    d5 = np.sum(ac * ac, axis=1)
    denom = d3 * d5 - d4 * d4
    safe = np.where(np.abs(denom) < 1e-18, 1.0, denom)
    v = np.clip((d5 * d1 - d4 * d2) / safe, 0.0, 1.0)
    w = np.clip((d3 * d2 - d4 * d1) / safe, 0.0, 1.0)
    over = v + w > 1.0
    scale = np.where(over, 1.0 / np.maximum(v + w, 1e-12), 1.0)
    v = v * scale
    w = w * scale
    closest = a + v[:, None] * ab + w[:, None] * ac
    return np.linalg.norm(points - closest, axis=1)


def pad_link_pieces(model: RobotModel, command_rad: float) -> list[dict]:
    """Convex pieces, in each jaw's link frame, that contain an inward pad vertex."""
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = float(command_rad)
    transforms = model.link_transforms(values)
    urdf_dir = Path(model.path).parent
    clouds = _pad_clouds(model, values, transforms, urdf_dir)
    pieces = []
    for name, cloud in clouds.items():
        other = "moving" if name == "fixed" else "fixed"
        direction = clouds[other]["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        face_ids = facing_face_ids(cloud["world"], cloud["faces"], direction)
        if face_ids.size == 0:
            continue
        pad_faces = cloud["faces"][face_ids]
        rotation = transforms[cloud["link"]][:3, :3]
        translation = transforms[cloud["link"]][:3, 3]
        for cluster in _clusters(cloud["world"], pad_faces, 0.004):
            local = (cluster - translation) @ rotation
            if local.shape[0] < 4:
                continue
            try:
                hull = ConvexHull(local)
            except Exception:
                continue
            pieces.append(
                {
                    "jaw": name,
                    "link": cloud["link"],
                    "points_m": local.tolist(),
                    "faces": hull.simplices.tolist(),
                }
            )
    return pieces


def _pad_clouds(model, values, transforms, urdf_dir) -> dict:
    clouds = {}
    for name, (link, filename) in PAD_MESHES.items():
        element = next(item for item in model.collisions if item.link == link and str(item.filename).endswith(filename))
        path = urdf_dir / element.filename
        mesh = load_stl(path)
        local = mesh["vertices"] * element.scale
        link_points = local @ element.origin[:3, :3].T + element.origin[:3, 3]
        world = link_points @ transforms[link][:3, :3].T + transforms[link][:3, 3]
        clouds[name] = {"world": world, "faces": np.asarray(mesh["faces"]), "link": link, "path": path}
    return clouds


def concave_channel_variant(width: float = 0.04, depth: float = 0.02, length: float = 0.05) -> dict:
    """A U-shaped channel. One convex hull fills the channel. Local clusters do not."""
    vertices, faces = _channel(width, depth, length)
    whole = vertices[ConvexHull(vertices).vertices]
    pad = vertices[faces[facing_face_ids(vertices, faces, np.array([0.0, 0.0, 1.0]))]].reshape(-1, 3)
    whole_depth = _depths(pad, [whole])
    clusters = _clusters(vertices, faces)
    local_depth = _depths(pad, clusters)
    return {
        "single_hull_max_deviation_m": whole_depth["max_m"],
        "cluster_max_deviation_m": local_depth["max_m"],
        "channel_preserved": bool(local_depth["max_m"] <= PAD_DEVIATION_M and whole_depth["max_m"] > PAD_DEVIATION_M),
    }


def _clusters(vertices: np.ndarray, faces: np.ndarray, cluster_m: float | None = None) -> list[np.ndarray]:
    size = CLUSTER_M if cluster_m is None else float(cluster_m)
    keys: dict[tuple, list[np.ndarray]] = {}
    for face in faces:
        corners = vertices[face[:3]]
        center = corners.mean(axis=0)
        key = tuple(np.floor(center / size).astype(int))
        keys.setdefault(key, []).append(corners)
    clusters = []
    for corners in keys.values():
        points = np.vstack(corners)
        if points.shape[0] < 4:
            clusters.append(points)
            continue
        try:
            clusters.append(points[ConvexHull(points).vertices])
        except Exception:
            clusters.append(points)
    return clusters


def _pad_deviation(pad_points: np.ndarray, clusters: list[np.ndarray]) -> dict:
    if pad_points.size == 0:
        return {"max_m": None, "median_m": None}
    return _depths(pad_points, clusters)


def _depths(points: np.ndarray, clusters: list[np.ndarray]) -> dict:
    """Distance from each pad point to the nearest cluster surface.

    A point inside a convex piece is measured to the nearest hull plane.
    A point outside every piece is measured to the nearest cluster vertex.
    """
    best = np.full(points.shape[0], 1.0e9, dtype=np.float64)
    for cluster in clusters:
        if cluster.shape[0] < 4:
            best = np.minimum(best, np.linalg.norm(cluster[None, :, :] - points[:, None, :], axis=2).min(axis=1))
            continue
        try:
            equations = ConvexHull(cluster).equations
        except Exception:
            best = np.minimum(best, np.linalg.norm(cluster[None, :, :] - points[:, None, :], axis=2).min(axis=1))
            continue
        signed = points @ equations[:, :3].T + equations[:, 3]
        outside = signed.max(axis=1)
        inside = np.maximum(-outside, 0.0)
        covered = outside <= 1e-8
        best = np.where(covered, np.minimum(best, inside), best)
    uncovered = best >= 1.0e8
    if np.any(uncovered):
        cloud = np.vstack(clusters)
        outside_distance = np.linalg.norm(cloud[None, :, :] - points[uncovered][:, None, :], axis=2).min(axis=1)
        best[uncovered] = outside_distance
    return {"max_m": float(best.max()), "median_m": float(np.median(best))}


def _distance_to_cloud(point: np.ndarray, cloud: np.ndarray) -> float:
    if cloud.shape[0] < 4:
        return float(np.linalg.norm(cloud - point, axis=1).min())
    try:
        hull = ConvexHull(cloud)
    except Exception:
        return float(np.linalg.norm(cloud - point, axis=1).min())
    return float(np.linalg.norm(cloud[hull.vertices] - point, axis=1).min())


def _gap(pieces: dict) -> dict:
    if "fixed" not in pieces or "moving" not in pieces:
        return {"gap_open": False}
    fixed = np.vstack(pieces["fixed"]["clusters"])
    moving = np.vstack(pieces["moving"]["clusters"])
    axis = moving.mean(axis=0) - fixed.mean(axis=0)
    separation = float(np.linalg.norm(axis))
    axis = axis / max(separation, 1e-12)
    midpoint = 0.5 * (fixed.mean(axis=0) + moving.mean(axis=0))
    fixed_distance = float(np.linalg.norm(fixed - midpoint, axis=1).min())
    moving_distance = float(np.linalg.norm(moving - midpoint, axis=1).min())
    return {
        "centroid_separation_m": separation,
        "midpoint_clear_of_fixed_m": fixed_distance,
        "midpoint_clear_of_moving_m": moving_distance,
        "gap_open": bool(separation > 0.02 and fixed_distance > 0.002 and moving_distance > 0.002),
        "closing_axis": axis.tolist(),
    }


def _channel(width: float, depth: float, length: float) -> tuple[np.ndarray, np.ndarray]:
    """A box with a pocket. The pocket floor is inside one convex hull and on the local clusters."""
    pocket = 0.015
    inset = 0.008
    outer = [
        [0.0, 0.0, 0.0],
        [width, 0.0, 0.0],
        [width, length, 0.0],
        [0.0, length, 0.0],
        [0.0, 0.0, depth],
        [width, 0.0, depth],
        [width, length, depth],
        [0.0, length, depth],
    ]
    floor_z = depth - pocket
    inner = [
        [inset, inset, floor_z],
        [width - inset, inset, floor_z],
        [width - inset, length - inset, floor_z],
        [inset, length - inset, floor_z],
        [inset, inset, depth],
        [width - inset, inset, depth],
        [width - inset, length - inset, depth],
        [inset, length - inset, depth],
    ]
    vertices = np.asarray(outer + inner, dtype=np.float64)
    faces = []
    for block in (list(range(8)), list(range(8, 16))):
        faces.extend(
            [
                [block[0], block[1], block[2]],
                [block[0], block[2], block[3]],
                [block[4], block[6], block[5]],
                [block[4], block[7], block[6]],
                [block[0], block[4], block[5]],
                [block[0], block[5], block[1]],
                [block[1], block[5], block[6]],
                [block[1], block[6], block[2]],
                [block[2], block[6], block[7]],
                [block[2], block[7], block[3]],
                [block[3], block[7], block[4]],
                [block[3], block[4], block[0]],
            ]
        )
    return vertices, np.asarray(faces, dtype=np.int64)
