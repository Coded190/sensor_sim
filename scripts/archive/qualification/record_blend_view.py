"""Record the camera and lights in a blend copy. The copy is not saved.

Invoke with the indoors Python:

    indoors/bin/python scripts/qualification/record_blend_view.py \
        /path/to/scene_copy.blend /path/to/view.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _matrix(value) -> list[list[float]]:
    return [[float(value[row][column]) for column in range(4)] for row in range(4)]


def _world(scene) -> dict:
    world = scene.world
    if world is None or not world.use_nodes or world.node_tree is None:
        return {"present": False}
    sky = next((node for node in world.node_tree.nodes if node.type == "TEX_SKY"), None)
    record = {"present": True, "sky_type": None if sky is None else str(sky.sky_type)}
    if sky is None or sky.sky_type != "NISHITA":
        return record
    elevation = float(sky.sun_elevation)
    rotation = float(sky.sun_rotation)
    record.update(
        {
            "sun_elevation_rad": elevation,
            "sun_rotation_rad": rotation,
            "sun_size_rad": float(sky.sun_size),
            "sun_intensity": float(sky.sun_intensity),
            "sun_disc": bool(sky.sun_disc),
            "altitude_m": float(sky.altitude),
            "air_density": float(sky.air_density),
            "dust_density": float(sky.dust_density),
            "ozone_density": float(sky.ozone_density),
            "sun_direction_world": [
                math.cos(elevation) * math.sin(rotation),
                math.cos(elevation) * math.cos(rotation),
                math.sin(elevation),
            ],
            "direction_definition": "Z up. (cos(elevation)*sin(rotation), cos(elevation)*cos(rotation), sin(elevation))",
        }
    )
    return record


def main() -> None:
    blend = Path(sys.argv[1]).resolve()
    destination = Path(sys.argv[2]).resolve()
    before = blend.stat().st_mtime_ns
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    camera = bpy.data.objects.get("camera_0_0") or scene.camera
    world_matrix = camera.matrix_world.copy()
    forward = -world_matrix.to_3x3().col[2]
    floor_z = None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or ".floor" not in obj.name:
            continue
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        top = max(float(corner.z) for corner in corners)
        floor_z = top if floor_z is None else max(floor_z, top)
    lights = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            continue
        # hide_viewport leaves matrix_world at the origin. The window portals
        # are parented that way; parent @ parent_inverse @ basis is the window.
        parent = obj.parent.matrix_world if obj.parent is not None else obj.matrix_world
        composed = parent @ obj.matrix_parent_inverse @ obj.matrix_basis
        reported = obj.matrix_world.to_translation()
        lights.append(
            {
                "name": obj.name,
                "blender_type": obj.data.type,
                "energy_w": float(obj.data.energy),
                "shadow_soft_size_m": float(getattr(obj.data, "shadow_soft_size", 0.0)),
                "size_m": float(getattr(obj.data, "size", 0.0)),
                "hide_render": bool(obj.hide_render),
                "hide_viewport": bool(obj.hide_viewport),
                "is_portal": bool(getattr(obj.data, "cycles", None) and obj.data.cycles.is_portal),
                "reported_translation_m": [float(reported[index]) for index in range(3)],
                "translation_m": [float(composed.to_translation()[index]) for index in range(3)],
                "composed_matrix": [[float(composed[row][column]) for column in range(4)] for row in range(4)],
            }
        )
    payload = {
        "renderer": "Blender Cycles",
        "visualizer": "Infinigen generate_indoors --task render. Infinigen does not draw the room itself.",
        "blender_version": bpy.app.version_string,
        "blend": str(blend),
        "blend_saved": False,
        "blend_mtime_ns_unchanged": blend.stat().st_mtime_ns == before,
        "cycles_in_file": {
            "engine": scene.render.engine,
            "samples": int(scene.cycles.samples),
            "exposure": float(scene.cycles.film_exposure),
            "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        },
        "infinigen_render_settings": {
            "source": "base_indoors.gin includes base.gin, then overrides exposure and adaptive_threshold",
            "samples": 8192,
            "min_samples": 0,
            "adaptive_threshold": 0.005,
            "exposure": 3.0,
            "denoise": False,
            "resolution": [1280, 720],
            "camera_id": [0, 0],
        },
        "camera": {
            "name": camera.name,
            "origin_m": [float(world_matrix.to_translation()[index]) for index in range(3)],
            "forward": [float(forward[index]) for index in range(3)],
            "up": [float(world_matrix.to_3x3().col[1][index]) for index in range(3)],
            "lens_mm": float(camera.data.lens),
            "sensor_width_mm": float(camera.data.sensor_width),
            "sensor_height_mm": float(camera.data.sensor_height),
            "sensor_fit": camera.data.sensor_fit,
            "clip_start_m": float(camera.data.clip_start),
            "clip_end_m": float(camera.data.clip_end),
            "matrix_world": _matrix(world_matrix),
            "floor_z_m": floor_z,
        },
        "lights": lights,
        "world": _world(scene),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if blend.stat().st_mtime_ns != before:
        raise SystemExit("reason=blend_copy_saved")
    print(
        f"event=blend_view renderer=BlenderCycles camera={camera.name} "
        f"lights={len(lights)} unchanged=true",
        flush=True,
    )


if __name__ == "__main__":
    main()
