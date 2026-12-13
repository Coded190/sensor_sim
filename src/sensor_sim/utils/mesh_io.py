"""Mesh readers and writers (OBJ, binary PLY, STL) with no simulator dependencies."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

OBJ_DECIMALS = 9


def quantize(values: np.ndarray, decimals: int = OBJ_DECIMALS) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.round(array, decimals)


def write_obj(vertices: np.ndarray, polygons: list[list[int]], *, name: str = "mesh") -> bytes:
    """Serialize one mesh. Vertex order, face order, and winding are preserved."""
    vertices = quantize(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    lines = [f"# sensor_sim indoor obj 1 name={name}", f"o {name}"]
    for vertex in vertices:
        lines.append(f"v {vertex[0]:.9f} {vertex[1]:.9f} {vertex[2]:.9f}")
    for polygon in polygons:
        if len(polygon) < 3:
            raise ValueError("a face needs at least three vertices")
        indexes = " ".join(str(int(index) + 1) for index in polygon)
        lines.append(f"f {indexes}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def read_ply_mesh(path: Path) -> dict:
    """Read a binary little-endian PLY with positions, normals, and optional UVs."""
    raw = Path(path).read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    lines = header.decode("ascii", errors="replace").splitlines()
    counts = {}
    vertex_properties = []
    in_vertex = False
    for line in lines:
        if line.startswith("element "):
            kind, count = line.split()[1], int(line.split()[2])
            counts[kind] = count
            in_vertex = kind == "vertex"
        elif in_vertex and line.startswith("property "):
            vertex_properties.append(line.split()[-1])
    width = len(vertex_properties)
    record = np.dtype([("values", "<f4", (width,))])
    vertices_raw = np.frombuffer(body, dtype=record, count=counts["vertex"])
    values = vertices_raw["values"]
    index = {name: position for position, name in enumerate(vertex_properties)}
    points = np.stack([values[:, index["x"]], values[:, index["y"]], values[:, index["z"]]], axis=1).astype(np.float64)
    normals = None
    if {"nx", "ny", "nz"} <= set(index):
        normals = np.stack([values[:, index["nx"]], values[:, index["ny"]], values[:, index["nz"]]], axis=1).astype(
            np.float64
        )
    texcoords = None
    for first, second in (("s", "t"), ("u", "v")):
        if {first, second} <= set(index):
            texcoords = np.stack([values[:, index[first]], values[:, index[second]]], axis=1).astype(np.float64)
    offset = counts["vertex"] * width * 4
    face_bytes = body[offset:]
    faces = []
    cursor = 0
    for _ in range(counts.get("face", 0)):
        count = face_bytes[cursor]
        cursor += 1
        indices = np.frombuffer(face_bytes, dtype="<i4", count=count, offset=cursor)
        cursor += 4 * count
        faces.append([int(item) for item in indices])
    corners = []
    for face in faces:
        corners.append(
            [
                (vertex, vertex if texcoords is not None else None, vertex if normals is not None else None)
                for vertex in face
            ]
        )
    mesh = {"vertices": points, "corners": corners, "face_materials": ["default"] * len(corners)}
    if texcoords is not None:
        mesh["texcoords"] = texcoords
    if normals is not None:
        mesh["normals"] = normals
    return mesh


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
