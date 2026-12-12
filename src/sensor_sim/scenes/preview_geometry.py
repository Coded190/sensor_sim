"""Pose the Franka and the T for a place_t rollout frame.

The T starts 4 cm before the mark along the base-to-goal direction. Each
predicted chunk row is a world delta. The hand is solved 10 cm above the T."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from sensor_sim.robots.franka.placement import solve_hand
from sensor_sim.robots.franka.spec import PANDA_JOINTS, package_path
from sensor_sim.robots.kinematics import RobotModel, visual_world
from sensor_sim.tasks.place_t.expert import expert_chunk


def approach_start(goal: np.ndarray, base: np.ndarray) -> np.ndarray:
    """World position of the T center at the start of the 4 cm approach."""
    start = np.asarray(goal, dtype=np.float64).copy()
    direction = start[:2] - np.asarray(base, dtype=np.float64)[:2]
    length = float(np.linalg.norm(direction))
    if length > 1e-8:
        start[:2] = start[:2] - direction / length * 0.04
    start[2] = float(goal[2]) + 0.01
    return start


def t_centers(goal: np.ndarray, base: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """Eight T centers. Row 0 is after the first predicted delta."""
    start = approach_start(goal, base)
    deltas = np.asarray(chunk, dtype=np.float64)[:, :3]
    return start + np.cumsum(deltas, axis=0)


def t_triangles(center: np.ndarray, yaw: float, scale: float = 1.0) -> np.ndarray:
    """Two boxes forming a T, returned as an (N, 3) triangle soup in world."""
    stem = _box(0.015, 0.04, 0.012)
    bar = _box(0.05, 0.012, 0.012)
    bar[:, 1] += 0.022
    local = np.vstack([stem, bar]) * float(scale)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return local @ rotation.T + np.asarray(center, dtype=np.float64)


def arm_triangles(
    model: RobotModel, joints: np.ndarray, base: np.ndarray, finger: float, scale: float = 1.0
) -> np.ndarray:
    """Panda visual meshes posed in the world. ``finger`` is the gripper opening in meters."""
    positions = {name: float(value) for name, value in zip(PANDA_JOINTS, joints, strict=True)}
    for joint in model.joints:
        if "finger" in joint.name and joint.name not in positions:
            positions[joint.name] = float(finger)
    transforms = model.link_transforms(positions, base)
    parts = []
    for element in model.visuals:
        if not element.filename:
            continue
        mesh_path = package_path(element.filename, Path(model.path))
        if not mesh_path.is_file():
            continue
        local = _read_mesh(mesh_path)
        world = visual_world(transforms[element.link], element)
        points = np.hstack([local, np.ones((len(local), 1))]) @ world.T
        placed = points[:, :3]
        if float(scale) != 1.0:
            origin = np.asarray(base, dtype=np.float64)[:3, 3]
            placed = origin + (placed - origin) * float(scale)
        parts.append(placed)
    if not parts:
        raise FileNotFoundError("reason=arm_mesh_missing")
    return np.vstack(parts)


def hand_joints(model: RobotModel, base: np.ndarray, mark: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """IK above the T. The recorded goal joints are used when the solve fails."""
    solved = solve_hand(model, base, np.asarray(mark, dtype=np.float64))
    if solved is None:
        return np.asarray(fallback, dtype=np.float64)
    return solved


def _read_mesh(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".dae":
        return _read_collada(path)
    return _read_stl(path)


def _read_collada(path: Path) -> np.ndarray:
    """Triangle soup in the link frame.

    The Franka visual files store each part in its own geometry and put the
    link-frame translation in the visual-scene node matrix. That matrix is
    written row-major, with the translation in the last column.
    """
    root = ET.parse(path).getroot()
    namespace = root.tag.split("}")[0].strip("{") if root.tag.startswith("{") else ""

    def tag(name: str) -> str:
        return f"{{{namespace}}}{name}" if namespace else name

    geometries: dict[str, np.ndarray] = {}
    for geometry in root.iter(tag("geometry")):
        parts = []
        for mesh in geometry.findall(tag("mesh")):
            arrays = {}
            for array in mesh.iter(tag("float_array")):
                arrays[array.get("id")] = np.fromstring(array.text or "", sep=" ", dtype=np.float64)
            for prim in mesh.findall(tag("triangles")):
                vertex_input = next(item for item in prim.findall(tag("input")) if item.get("semantic") == "VERTEX")
                vertices_id = vertex_input.get("source", "").lstrip("#")
                vertices_node = next(node for node in mesh.findall(tag("vertices")) if node.get("id") == vertices_id)
                position_source = next(
                    item.get("source", "").lstrip("#")
                    for item in vertices_node.findall(tag("input"))
                    if item.get("semantic") == "POSITION"
                )
                positions = arrays[position_source + "-array"].reshape(-1, 3)
                offset = int(vertex_input.get("offset", "0"))
                stride = len(prim.findall(tag("input")))
                index_node = prim.find(tag("p"))
                if index_node is None:
                    raise ValueError(f"reason=dae_indices_missing path={path}")
                indices = np.fromstring(index_node.text or "", sep=" ", dtype=np.int64)
                parts.append(positions[indices[offset::stride]])
        if parts:
            geometries[geometry.get("id") or ""] = np.vstack(parts)
    if not geometries:
        raise ValueError(f"reason=dae_empty path={path}")
    placed = []
    used: set[str] = set()
    for node in root.iter(tag("node")):
        instance = node.find(tag("instance_geometry"))
        if instance is None:
            continue
        geometry_id = instance.get("url", "").lstrip("#")
        if geometry_id not in geometries:
            continue
        points = geometries[geometry_id]
        matrix_node = node.find(tag("matrix"))
        matrix_text = matrix_node.text if matrix_node is not None else None
        if matrix_text and matrix_text.strip():
            matrix = np.fromstring(matrix_text, sep=" ", dtype=np.float64).reshape(4, 4)
            homogeneous = np.hstack([points, np.ones((len(points), 1))])
            points = (homogeneous @ matrix.T)[:, :3]
        placed.append(points)
        used.add(geometry_id)
    for geometry_id, points in geometries.items():
        if geometry_id not in used:
            placed.append(points)
    return np.vstack(placed)


def _read_stl(path: Path) -> np.ndarray:
    """STL vertices. A short binary file is read only as far as its bytes allow."""
    data = Path(path).read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:200].lower():
        rows = []
        for line in data.decode("utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not rows:
            raise ValueError(f"reason=stl_empty path={path}")
        return np.asarray(rows, dtype=np.float64)
    declared = struct.unpack_from("<I", data, 80)[0]
    count = min(declared, max((len(data) - 84) // 50, 0))
    if count == 0:
        raise ValueError(f"reason=stl_empty path={path}")
    vertices = np.empty((count * 3, 3), dtype=np.float64)
    offset = 84
    for index in range(count):
        values = struct.unpack_from("<12fH", data, offset)
        vertices[index * 3 : (index + 1) * 3] = np.asarray(values[3:12], dtype=np.float64).reshape(3, 3)
        offset += 50
    return vertices


def write_obj(path: Path, triangles: np.ndarray) -> None:
    """Weld vertices to 0.1 mm, then write faces. Shared vertices give the mesh smooth normals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
    keys = np.round(points * 1.0e4).astype(np.int64)
    _, unique_index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    welded = points[unique_index]
    faces = inverse.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    vertex_lines = [f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}" for vertex in welded]
    face_lines = [f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}" for face in faces]
    path.write_text("\n".join(vertex_lines + face_lines) + "\n", encoding="utf-8")


def _box(width: float, depth: float, height: float) -> np.ndarray:
    x, y, z = width / 2.0, depth / 2.0, height / 2.0
    corners = np.array(
        [
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ],
        dtype=np.float64,
    )
    # Counter-clockwise seen from outside, so normals point out.
    faces = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 5, 4),
        (0, 1, 5),
        (1, 6, 5),
        (1, 2, 6),
        (2, 7, 6),
        (2, 3, 7),
        (3, 4, 7),
        (3, 0, 4),
    )
    return np.vstack([corners[list(face)] for face in faces])


def expert_reference(goal: list[float], base: list[float], yaw: float) -> np.ndarray:
    return expert_chunk(goal, base, yaw).numpy()
