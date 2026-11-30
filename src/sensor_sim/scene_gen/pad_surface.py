"""Source-mesh pad audit for the SO-ARM101 jaws.

The comparison frame is the robot root at the recorded joint configuration.
STL vertices are transformed by the link pose and the URDF collision origin
before ``facing_face_ids`` is called. An empty face set is kept. A candidate
that sits more than 1 mm inside the mesh convex hull is not treated as a
surface the imported ``convexHull`` collider preserves.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from sensor_sim.scene_gen.gripper_geometry_v2 import facing_face_ids
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, RobotModel, load_urdf

PAD_MESHES = {
    "fixed": ("gripper_link", "wrist_roll_follower_so101_v1.stl"),
    "moving": ("moving_jaw_so101_v1_link", "moving_jaw_so101_v1.stl"),
}
NON_PAD_MESHES = {
    "servo": ("gripper_link", "sts3215_03a_v1.stl"),
    "wrist": ("wrist_link", "wrist_roll_pitch_so101_v2.stl"),
}
HULL_SURFACE_M = 0.001
REFERENCE_JOINTS = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]


def load_stl(path: Path) -> dict:
    """Load a binary or ASCII STL. Face indices index welded vertices."""
    data = Path(path).read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:200].lower():
        return _ascii_stl(data.decode("utf-8", errors="ignore"))
    count = struct.unpack_from("<I", data, 80)[0]
    if 84 + count * 50 != len(data):
        return _ascii_stl(data.decode("utf-8", errors="ignore"))
    corners = np.empty((count, 3, 3), dtype=np.float64)
    stored = np.empty((count, 3), dtype=np.float64)
    offset = 84
    for index in range(count):
        values = struct.unpack_from("<12fH", data, offset)
        stored[index] = values[0:3]
        corners[index] = np.array(values[3:12], dtype=np.float64).reshape(3, 3)
        offset += 50
    return _weld(corners, stored)


def audit_pads(urdf_path: Path, collision_audit_path: Path) -> dict:
    urdf_path = Path(urdf_path)
    collision_audit_path = Path(collision_audit_path)
    model = load_urdf(urdf_path)
    audit = json.loads(collision_audit_path.read_text(encoding="utf-8"))
    positions = model.controlled_positions(REFERENCE_JOINTS)
    transforms = model.link_transforms(positions)
    meshes = {}
    for name, (link, filename) in {**PAD_MESHES, **NON_PAD_MESHES}.items():
        meshes[name] = _mesh_record(model, transforms, link, filename, urdf_path.parent)
        meshes[name]["imported"] = _imported(audit, filename)
    fixed = meshes["fixed"]
    moving = meshes["moving"]
    fixed_direction = _toward(moving["centroid_root_m"], fixed["centroid_root_m"])
    moving_direction = _toward(fixed["centroid_root_m"], moving["centroid_root_m"])
    fixed["candidate"] = _candidate(fixed, fixed_direction)
    moving["candidate"] = _candidate(moving, moving_direction)
    for name in NON_PAD_MESHES:
        direction = _toward(fixed["centroid_root_m"], meshes[name]["centroid_root_m"])
        meshes[name]["candidate"] = _candidate(meshes[name], direction)
    pair = _pair_metrics(fixed, moving, meshes["servo"], meshes["wrist"])
    preserved = bool(fixed["candidate"]["preserved_by_convex_hull"] and moving["candidate"]["preserved_by_convex_hull"])
    facing = bool(pair["source_surfaces_face_each_other"])
    non_pad_clear = pair["minimum_distance_to_non_pad_m"] is not None and pair["minimum_distance_to_non_pad_m"] > HULL_SURFACE_M
    defensible = facing and preserved and non_pad_clear and fixed["candidate"]["face_count"] > 0 and moving["candidate"]["face_count"] > 0
    return {
        "status": "passed" if defensible else "blocked",
        "stage": "2_pad_surface_audit",
        "reason": "pad_surfaces_defensible" if defensible else "collision_representation_does_not_preserve_a_facing_pad",
        "urdf_path": str(urdf_path),
        "urdf_sha256": model.sha256,
        "collision_audit_path": str(collision_audit_path),
        "collision_audit_sha256": hashlib.sha256(Path(collision_audit_path).read_bytes()).hexdigest(),
        "reference_joint_names": list(CONTROLLED_JOINTS),
        "reference_joint_position_rad": REFERENCE_JOINTS,
        "coordinate_frame": "robot_root_after_link_and_collision_origin",
        "hull_surface_tolerance_m": HULL_SURFACE_M,
        "meshes": meshes,
        "pair": pair,
        "defensible_pad_surface": defensible,
        "switch_to_sdf": False,
        "note": "An empty facing_face_ids result is not replaced. A source face more than 1 mm inside its convex hull is not a surface the convexHull collider preserves.",
    }


def _mesh_record(model: RobotModel, transforms: dict, link: str, filename: str, urdf_dir: Path) -> dict:
    matches = [item for item in model.collisions if item.link == link and item.filename.endswith(filename)]
    if len(matches) != 1:
        raise ValueError(f"reason=collision_element link={link} file={filename} count={len(matches)}")
    element = matches[0]
    path = (urdf_dir / element.filename).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    mesh = load_stl(path)
    local = transforms[link] @ element.origin
    rotation = local[:3, :3]
    vertices = _apply(local, mesh["vertices"], element.scale)
    normals = _unit_rows(mesh["normals"] @ rotation.T)
    hull = _hull_depth(vertices)
    return {
        "link": link,
        "filename": element.filename,
        "path": str(path),
        "sha256": digest,
        "origin_xyz_m": element.origin[:3, 3].tolist(),
        "origin_rpy_rad": _rpy_from_matrix(element.origin[:3, :3]),
        "scale": element.scale.tolist(),
        "vertex_count": int(mesh["vertices"].shape[0]),
        "face_count": int(mesh["faces"].shape[0]),
        "connected_components": _components(mesh["faces"]),
        "bounds_root_m": {"min_m": vertices.min(axis=0).tolist(), "max_m": vertices.max(axis=0).tolist()},
        "normal_mean_root": normals.mean(axis=0).tolist(),
        "stored_normal_agreement": float(np.mean(np.sum(_unit_rows(mesh["stored_normals"]) * _unit_rows(mesh["normals"]), axis=1) > 0.5)),
        "centroid_root_m": vertices.mean(axis=0).tolist(),
        "hull": hull,
        "_vertices": vertices,
        "_faces": mesh["faces"],
        "_normals": normals,
    }


def _candidate(mesh: dict, direction: np.ndarray) -> dict:
    faces = facing_face_ids(mesh["_vertices"], mesh["_faces"], direction)
    if faces.size == 0:
        return {
            "face_count": 0,
            "face_ids_head": [],
            "area_m2": 0.0,
            "centroid_root_m": None,
            "normal_root": None,
            "expected_inward_direction_root": direction.tolist(),
            "normal_frame": "robot_root",
            "winding": "edge_cross_product_of_welded_vertices",
            "preserved_by_convex_hull": False,
            "hull_depth_median_m": None,
            "empty_reason": "facing_face_ids_returned_no_faces",
        }
    triangles = mesh["_faces"][faces]
    corners = mesh["_vertices"][triangles]
    areas, normals = _triangle_areas(corners)
    area = float(areas.sum())
    centroid = np.average(corners.mean(axis=1), axis=0, weights=areas) if area > 0.0 else corners.mean(axis=(0, 1))
    normal = _unit(np.average(normals, axis=0, weights=np.maximum(areas, 1e-16)))
    depth = _point_hull_depth(mesh["_vertices"], np.vstack([centroid, corners.reshape(-1, 3)]))
    median = float(np.median(depth[1:]))
    return {
        "face_count": int(faces.size),
        "face_ids_head": [int(item) for item in faces[:20]],
        "area_m2": area,
        "centroid_root_m": centroid.tolist(),
        "normal_root": normal.tolist(),
        "expected_inward_direction_root": direction.tolist(),
        "normal_alignment": float(normal @ _unit(direction)),
        "normal_frame": "robot_root",
        "winding": "edge_cross_product_of_welded_vertices",
        "hull_depth_of_centroid_m": float(depth[0]),
        "hull_depth_median_m": median,
        "preserved_by_convex_hull": bool(median <= HULL_SURFACE_M),
    }


def _pair_metrics(fixed: dict, moving: dict, servo: dict, wrist: dict) -> dict:
    fixed_candidate = fixed["candidate"]
    moving_candidate = moving["candidate"]
    face = False
    separation = None
    if fixed_candidate["normal_root"] is not None and moving_candidate["normal_root"] is not None:
        face = float(np.dot(fixed_candidate["normal_root"], moving_candidate["normal_root"])) < 0.0
        separation = float(np.linalg.norm(np.array(fixed_candidate["centroid_root_m"]) - np.array(moving_candidate["centroid_root_m"])))
    non_pad = []
    if fixed_candidate["centroid_root_m"] is not None:
        origin = np.array(fixed_candidate["centroid_root_m"])
        for mesh in (servo, wrist):
            tree = cKDTree(mesh["_vertices"])
            non_pad.append(float(tree.query(origin)[0]))
    return {
        "source_surfaces_face_each_other": face,
        "candidate_centroid_separation_m": separation,
        "minimum_distance_to_non_pad_m": None if not non_pad else float(min(non_pad)),
        "non_pad_face_counts": {"servo": servo["candidate"]["face_count"], "wrist": wrist["candidate"]["face_count"]},
    }


def public_mesh(mesh: dict) -> dict:
    return {key: value for key, value in mesh.items() if not key.startswith("_")}


def _imported(audit: dict, filename: str) -> dict:
    rows = []
    for item in audit.get("prims", audit.get("collision_prims", [])):
        match = item.get("source_match") or {}
        if filename not in str(match.get("filename", "")) and filename not in str(item.get("path", "")):
            continue
        if item.get("mesh_collision_api") is not True:
            continue
        rows.append(
            {
                "path": item.get("path"),
                "approximation": item.get("approximation"),
                "applied_schemas": item.get("applied_schemas"),
                "source_sha256": match.get("sha256"),
            }
        )
    if not rows and isinstance(audit.get("colliders"), list):
        for item in audit["colliders"]:
            if filename in str(item):
                rows.append(item)
    confirmed = [row for row in rows if row.get("approximation") == "convexHull"]
    return {"matches": confirmed or rows, "convex_hull_confirmed": bool(confirmed)}


def _apply(transform: np.ndarray, vertices: np.ndarray, scale: np.ndarray) -> np.ndarray:
    scaled = np.asarray(vertices, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
    return scaled @ transform[:3, :3].T + transform[:3, 3]


def _weld(corners: np.ndarray, stored: np.ndarray) -> dict:
    index = {}
    vertices = []
    faces = np.empty((corners.shape[0], 3), dtype=np.int64)
    for face_index, triangle in enumerate(corners):
        for corner, point in enumerate(triangle):
            key = tuple(np.round(point, 7))
            slot = index.get(key)
            if slot is None:
                slot = len(vertices)
                index[key] = slot
                vertices.append(point)
            faces[face_index, corner] = slot
    cloud = np.asarray(vertices, dtype=np.float64)
    edges_u = cloud[faces[:, 1]] - cloud[faces[:, 0]]
    edges_v = cloud[faces[:, 2]] - cloud[faces[:, 0]]
    normals = np.cross(edges_u, edges_v)
    return {"vertices": cloud, "faces": faces, "normals": normals, "stored_normals": stored}


def _ascii_stl(text: str) -> dict:
    normals = []
    corners = []
    current = []
    current_normal = None
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 5 and parts[0] == "facet" and parts[1] == "normal":
            current_normal = [float(parts[2]), float(parts[3]), float(parts[4])]
        elif len(parts) == 4 and parts[0] == "vertex":
            current.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts and parts[0] == "endfacet" and len(current) == 3:
            normals.append(current_normal or [0.0, 0.0, 0.0])
            corners.append(current)
            current = []
    return _weld(np.asarray(corners, dtype=np.float64), np.asarray(normals, dtype=np.float64))


def _components(faces: np.ndarray) -> int:
    parent: dict[int, int] = {}

    def find(value: int) -> int:
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for face in faces:
        union(int(face[0]), int(face[1]))
        union(int(face[1]), int(face[2]))
    return len({find(int(vertex)) for face in faces for vertex in face})


def _hull_depth(vertices: np.ndarray) -> dict:
    hull = ConvexHull(vertices)
    equations = np.asarray(hull.equations, dtype=np.float64)
    depth = -(vertices @ equations[:, :3].T + equations[:, 3])
    inside = depth.max(axis=1)
    return {
        "hull_vertex_count": int(len(hull.vertices)),
        "max_depth_m": float(inside.max()),
        "median_depth_m": float(np.median(inside)),
    }


def _point_hull_depth(vertices: np.ndarray, points: np.ndarray) -> np.ndarray:
    hull = ConvexHull(vertices)
    equations = np.asarray(hull.equations, dtype=np.float64)
    depth = -(points @ equations[:, :3].T + equations[:, 3])
    return depth.max(axis=1)


def _triangle_areas(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normals, axis=1) * 0.5
    unit = np.zeros_like(normals)
    valid = area > 1e-16
    unit[valid] = normals[valid] / np.linalg.norm(normals[valid], axis=1)[:, None]
    return area, unit


def _toward(target: list[float], origin: list[float]) -> np.ndarray:
    return _unit(np.asarray(target, dtype=np.float64) - np.asarray(origin, dtype=np.float64))


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("reason=direction_degenerate")
    return np.asarray(vector, dtype=np.float64) / norm


def _unit_rows(normals: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(normals, axis=1)
    unit = np.zeros_like(normals)
    valid = lengths > 1e-12
    unit[valid] = normals[valid] / lengths[valid, None]
    return unit


def _rpy_from_matrix(rotation: np.ndarray) -> list[float]:
    pitch = float(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(rotation[2, 0]) < 0.999999:
        roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    else:
        roll = float(np.arctan2(-rotation[1, 2], rotation[1, 1]))
        yaw = 0.0
    return [roll, pitch, yaw]
