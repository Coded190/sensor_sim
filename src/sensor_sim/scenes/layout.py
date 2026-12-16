"""Read the T block and its support from a room's layout export."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from sensor_sim.errors import ClosedLoopError


def load_obj(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """Wavefront vertices and faces. Face indices are zero-based."""
    vertices = []
    faces = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(token.split("/")[0]) - 1 for token in line.split()[1:]]
            if len(corners) >= 3:
                faces.append(corners)
    if len(vertices) < 4 or len(faces) < 2:
        raise ClosedLoopError(f"reason=tee_mesh path={path} vertices={len(vertices)} faces={len(faces)}")
    return np.asarray(vertices, dtype=np.float64), faces


def tee_local_vertices(vertices: np.ndarray, center, yaw: float) -> np.ndarray:
    """Undo the setup pose ``build_setup`` baked into ``tee.obj``.

    ``tee.obj`` is ``t_triangles(center, yaw)`` in world. ``setup.blend``
    parents it to ``place_t_t`` with the inverse of that pose, so Blender
    shows the T at the empty's pose. Runtime posing by the empty's yaw needs
    vertices in the T's own frame, or the yaw is applied twice.
    """
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    inverse = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(vertices, dtype=np.float64) - np.asarray(center, dtype=np.float64)) @ inverse.T


def load_setup_tee(root: Path, scene: str) -> dict:
    """``tee.obj`` in the T's own frame, posed at the blend empty ``place_t_t``."""
    from sensor_sim.scenes.versions import resolved

    folder = resolved(Path(root) / "scenes" / scene) / "layout_mesh"
    path = folder / "tee.obj"
    manifest_path = folder / "manifest.json"
    for required in (path, manifest_path):
        if not required.is_file():
            raise ClosedLoopError(f"reason=scene_bundle_missing path={required}")
    vertices, faces = load_obj(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # build_setup wrote tee.obj at the place_t_t empty's setup pose: manifest
    # "tee" and "goal_yaw". The empty may have been moved since.
    setup_center = np.asarray(manifest["tee"], dtype=np.float64)
    setup_yaw = float(manifest["goal_yaw"])
    empties = json.loads((folder / "empties.json").read_text(encoding="utf-8"))
    place = empties["place_t_t"]
    return {
        "vertices": tee_local_vertices(vertices, setup_center, setup_yaw),
        "faces": faces,
        "setup_center": setup_center,
        "setup_yaw": setup_yaw,
        "position": np.asarray(place["location"], dtype=np.float64),
        "yaw": float(place["yaw"]),
        "path": path,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
    }


def signed_volume(vertices: np.ndarray, faces: list[list[int]]) -> float:
    """Volume enclosed by a closed mesh; negative when its faces wind inward."""
    points = np.asarray(vertices, dtype=np.float64)
    total = 0.0
    for face in faces:
        for second, third in zip(face[1:-1], face[2:], strict=True):
            total += float(np.dot(points[face[0]], np.cross(points[second], points[third])))
    return total / 6.0


def outward_faces(vertices: np.ndarray, faces: list[list[int]]) -> list[list[int]]:
    """Faces wound counter-clockwise seen from outside, which Mitsuba's one-sided BSDFs need.

    The tracked ``tee.obj`` files were built with inward winding, so Mitsuba
    returned zero radiance from every face and the T rendered black.
    """
    if signed_volume(vertices, faces) < 0.0:
        return [list(reversed(face)) for face in faces]
    return [list(face) for face in faces]


def write_centered_obj(tee: dict, path: Path) -> Path:
    """Write the centered mesh, wound outward, so Mitsuba loads the same vertices Isaac spawns."""
    vertices = np.asarray(tee["vertices"])
    lines = [f"v {row[0]:.8g} {row[1]:.8g} {row[2]:.8g}" for row in vertices]
    faces = outward_faces(vertices, tee["faces"])
    lines.extend("f " + " ".join(str(int(index) + 1) for index in face) for face in faces)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Parallel processes rewrite this cache file: write aside, then rename over it atomically.
    staging = destination.with_name(f".{destination.name}.{os.getpid()}")
    staging.write_text("\n".join(lines) + "\n", encoding="utf-8")
    staging.replace(destination)
    return destination
