"""Blender background render of posed Franka and T meshes inside a room blend.

    blender -b scene.blend --python scripts/policy/blender_place_rollout.py -- manifest.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main() -> None:
    manifest = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    room_names = {obj.name for obj in bpy.data.objects}
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    camera_data = bpy.data.cameras.new("place_t_camera")
    camera_data.clip_end = 100.0
    camera = bpy.data.objects.new("place_t_camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = Vector(manifest["camera_location"])
    target = Vector(manifest["camera_target"])
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    arm_material = _material("franka_gray", (0.45, 0.47, 0.5, 1.0))
    tee_material = _material("tee_red", (0.8, 0.15, 0.1, 1.0))
    goal_material = _material("goal_green", (0.15, 0.75, 0.25, 1.0))
    for job in manifest["jobs"]:
        out = Path(job["out"])
        out.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(job["frames"]):
            _drop_imported(room_names)
            _import(frame["arm"], arm_material)
            _import(frame["tee"], tee_material)
            if frame.get("goal"):
                _import(frame["goal"], goal_material)
            scene.render.filepath = str(out / f"frame_{index + 1:04d}.png")
            bpy.ops.render.render(write_still=True)
            print(
                f"event=rollout_frame scene={manifest['scene']} condition={job['condition']} frame={index + 1}",
                flush=True,
            )
    print(f"event=rollout_scene scene={manifest['scene']} jobs={len(manifest['jobs'])}", flush=True)


def _material(name: str, color: tuple[float, float, float, float]):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = color
        principled.inputs["Roughness"].default_value = 0.55
        if "Metallic" in principled.inputs:
            principled.inputs["Metallic"].default_value = 0.05
    material.diffuse_color = color
    return material


def _import(path: str, material) -> None:
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    imported = bpy.context.selected_objects
    for obj in imported:
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(material)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.shade_smooth()


def _drop_imported(room_names: set[str]) -> None:
    for obj in list(bpy.data.objects):
        if obj.name not in room_names and obj.name != "place_t_camera":
            bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == "__main__":
    main()
