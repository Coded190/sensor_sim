"""Export upward-face bins from a blend. Run with Blender, not system Python.

    blender --background --python scripts/policy/export_upward_bins.py -- SCENE.blend OUT.json
"""

from __future__ import annotations

import json
import sys

import bpy
from mathutils import Vector


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    blend, destination = argv
    bpy.ops.wm.open_mainfile(filepath=blend)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bins: dict[int, dict] = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        matrix = evaluated.matrix_world
        for triangle in mesh.loop_triangles:
            corners = [matrix @ mesh.vertices[index].co for index in triangle.vertices]
            edge_a = corners[1] - corners[0]
            edge_b = corners[2] - corners[0]
            normal = edge_a.cross(edge_b)
            length = normal.length
            if length < 1e-12:
                continue
            area = 0.5 * length
            if normal.z / length < 0.9 or area < 1e-8:
                continue
            centroid = (corners[0] + corners[1] + corners[2]) / 3.0
            key = int(round(centroid.z / 0.02))
            slot = bins.setdefault(key, {"z_sum": 0.0, "area": 0.0, "points": []})
            slot["z_sum"] += centroid.z * area
            slot["area"] += area
            if len(slot["points"]) < 4000:
                slot["points"].append([centroid.x, centroid.y])
        evaluated.to_mesh_clear()
    payload = {
        "bins": [
            {
                "z_m": slot["z_sum"] / slot["area"],
                "area_m2": slot["area"],
                "centroids": slot["points"],
            }
            for slot in bins.values()
            if slot["area"] > 0.0
        ]
    }
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(f"event=blend_bins bins={len(payload['bins'])} path={destination}", flush=True)


if __name__ == "__main__":
    main()
