"""Read the T block and its support from a room's layout export."""

from __future__ import annotations

import json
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


def load_setup_tee(root: Path, scene: str) -> dict:
    """Centered ``tee.obj`` posed at the blend empty ``place_t_t``."""
    folder = Path(root) / "reports/rss_place_t/setup/_mesh" / scene
    path = folder / "tee.obj"
    if not path.is_file():
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    vertices, faces = load_obj(path)
    centroid = vertices.mean(axis=0)
    empties = json.loads((folder / "empties.json").read_text(encoding="utf-8"))
    place = empties["place_t_t"]
    return {
        "vertices": vertices - centroid,
        "faces": faces,
        "file_centroid": centroid,
        "position": np.asarray(place["location"], dtype=np.float64),
        "yaw": float(place["yaw"]),
        "path": path,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
    }


def write_centered_obj(tee: dict, path: Path) -> Path:
    """Write the centered mesh so Mitsuba loads the same vertices Isaac spawns."""
    lines = [f"v {row[0]:.8g} {row[1]:.8g} {row[2]:.8g}" for row in np.asarray(tee["vertices"])]
    lines.extend("f " + " ".join(str(int(index) + 1) for index in face) for face in tee["faces"])
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
