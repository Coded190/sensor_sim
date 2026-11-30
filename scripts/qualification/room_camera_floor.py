"""Record camera_0 and the floor height under its forward ray. Does not save the blend."""

from __future__ import annotations

import json
import sys

import bpy


def main() -> None:
    blend = sys.argv[sys.argv.index("--") + 1]
    output = sys.argv[sys.argv.index("--") + 2]
    bpy.ops.wm.open_mainfile(filepath=blend)
    cameras = [obj for obj in bpy.data.objects if obj.type == "CAMERA" and obj.name.endswith("_0")]
    camera = cameras[0]
    matrix = camera.matrix_world
    origin = [float(matrix[row][3]) for row in range(3)]
    forward = [-float(matrix[row][2]) for row in range(3)]
    length = sum(value * value for value in forward) ** 0.5
    forward = [value / length for value in forward]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    best = None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or ".floor" not in obj.name:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if len(mesh.vertices) < 3:
                continue
            world = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
        finally:
            evaluated.to_mesh_clear()
        zs = [point.z for point in world]
        center = (
            sum(point.x for point in world) / len(world),
            sum(point.y for point in world) / len(world),
            max(zs),
        )
        # Point on the floor plane closest to the camera forward ray, using the floor's top Z.
        target = [origin[0] + forward[0] * 2.0, origin[1] + forward[1] * 2.0]
        distance = ((center[0] - target[0]) ** 2 + (center[1] - target[1]) ** 2) ** 0.5
        row = {"name": obj.name, "top_z_m": float(max(zs)), "distance_to_forward_m": float(distance), "vertices": len(world)}
        if best is None or row["distance_to_forward_m"] < best["distance_to_forward_m"]:
            best = row
    payload = {
        "camera_name": camera.name,
        "origin_m": origin,
        "forward": forward,
        "lens_mm": float(camera.data.lens),
        "sensor_width_mm": float(camera.data.sensor_width),
        "clip_start_m": float(camera.data.clip_start),
        "resolution": [int(bpy.context.scene.render.resolution_x), int(bpy.context.scene.render.resolution_y)],
        "floor": best,
        "matrix_world": [[float(matrix[row][column]) for column in range(4)] for row in range(4)],
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"event=camera_floor camera={camera.name} floor={None if best is None else best['name']} z={None if best is None else best['top_z_m']}", flush=True)


if __name__ == "__main__":
    main()
