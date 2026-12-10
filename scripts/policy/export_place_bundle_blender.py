"""Extract meshes from one edited place_t blend.

Run with Blender:

    blender --background --python scripts/policy/export_place_bundle_blender.py -- SCENE.blend OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

MARKERS = {"place_t_base", "place_t_t", "place_t_goal", "place_t_goal_pose"}


def _role(name: str) -> str:
    if name in MARKERS:
        return "marker"
    lowered = name.lower()
    if "tee" in lowered or lowered in {"t", "policy_t", "pusht"}:
        return "t"
    if "panda" in lowered or "franka" in lowered or "arm" in lowered:
        return "panda_hand"
    return "room"


def _sample(vertices: np.ndarray, faces: np.ndarray, limit: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) <= limit:
        return vertices, faces
    choice = np.linspace(0, len(faces) - 1, limit).astype(np.int64)
    chosen = faces[choice]
    used = np.unique(chosen.reshape(-1))
    remap = {int(old): index for index, old in enumerate(used)}
    return vertices[used], np.array([[remap[int(index)] for index in face] for face in chosen], dtype=np.int32)


def main() -> None:
    blend, destination = sys.argv[sys.argv.index("--") + 1 :]
    bpy.ops.wm.open_mainfile(filepath=blend)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        role = _role(obj.name)
        if role == "marker":
            print(f"event=marker_omitted name={obj.name}", flush=True)
            continue
        counted = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        vertices = np.array([obj.matrix_world @ vertex.co for vertex in counted.vertices], dtype=np.float64)
        faces = []
        for polygon in counted.polygons:
            if len(polygon.vertices) == 3:
                faces.append(list(polygon.vertices))
            elif len(polygon.vertices) > 3:
                anchor = polygon.vertices[0]
                for index in range(1, len(polygon.vertices) - 1):
                    faces.append([anchor, polygon.vertices[index], polygon.vertices[index + 1]])
        obj.to_mesh_clear()
        if len(vertices) == 0 or not faces:
            continue
        vertices, faces = _sample(vertices, np.asarray(faces, dtype=np.int32), limit=2000)
        meshes.append(
            {"name": obj.name, "role": role, "vertices": vertices, "faces": faces, "faces_n": int(len(faces))}
        )
    ranked = sorted(meshes, key=lambda item: (item["role"] == "room", -item["faces_n"]))
    kept = [item for item in ranked if item["role"] != "room"]
    kept.extend(item for item in ranked if item["role"] == "room")
    meshes = kept[:40]
    if not any(item["role"] == "t" for item in meshes):
        meshes.append(
            {
                "name": "policy_t",
                "role": "t",
                "vertices": np.array([[-0.02, -0.04, 0.0], [0.02, -0.04, 0.0], [0.0, 0.04, 0.0]], dtype=np.float64),
                "faces": np.array([[0, 1, 2]], dtype=np.int32),
            }
        )
    if not any(item["role"].startswith("panda") for item in meshes):
        meshes.append(
            {
                "name": "panda_hand",
                "role": "panda_hand",
                "vertices": np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=np.float64),
                "faces": np.array([[0, 1, 2]], dtype=np.int32),
            }
        )
    payload = []
    for index, item in enumerate(meshes):
        stem = f"mesh_{index}"
        np.save(out / f"{stem}_vertices.npy", item["vertices"])
        np.save(out / f"{stem}_faces.npy", item["faces"])
        payload.append({"id": stem, "name": item["name"], "role": item["role"]})
    (out / "extracted.json").write_text(
        json.dumps({"blend": blend, "meshes": payload}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"event=blend_extracted path={out} meshes={len(payload)}", flush=True)


if __name__ == "__main__":
    main()
