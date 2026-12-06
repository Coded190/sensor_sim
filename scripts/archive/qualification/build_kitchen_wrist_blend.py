"""Blender 4.5 script. Reads KITCHEN_WRIST_PAYLOAD and writes the wrist blend.

The camera offset uses the same local-frame update as VisionSim
``exposed_offset_camera``: ``location += matrix_world.to_3x3() @ offset``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
import mathutils

PAYLOAD = json.loads(Path(os.environ["KITCHEN_WRIST_PAYLOAD"]).read_text())


def assign_matrix(obj, rows: list[list[float]], frame: int) -> None:
    obj.matrix_world = mathutils.Matrix(rows)
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="rotation_euler", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)


def import_obj(path: str, name: str):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path)
    created = [obj for obj in bpy.data.objects if obj not in before]
    if not created:
        raise RuntimeError(f"obj import created nothing for {path}")
    parent = created[0]
    parent.name = name
    for extra in created[1:]:
        extra.parent = parent
    return parent


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=PAYLOAD["source_blend"])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.frame_start = 1
    scene.frame_end = len(PAYLOAD["frames"])
    scene.render.fps = 30

    light_data = bpy.data.lights.new("ceiling_panel", type="AREA")
    light_data.size = float(PAYLOAD["panel_size_m"])
    light_data.energy = float(PAYLOAD["panel_power_w"])
    light_data.color = (1.0, 1.0, 1.0)
    light = bpy.data.objects.new("ceiling_panel", light_data)
    scene.collection.objects.link(light)
    light.matrix_world = mathutils.Matrix.Identity(4)
    light.location = mathutils.Vector(PAYLOAD["panel_center_m"])

    copper = bpy.data.materials.new("policy_t")
    copper.use_nodes = True
    bsdf = copper.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = tuple(PAYLOAD["t_rgb"]) + (1.0,)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.0

    cubes = {}
    for name in ("t_stem", "t_bar"):
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        obj = bpy.context.object
        obj.name = name
        obj.data.materials.append(copper)
        cubes[name] = obj

    arm = {}
    for record in PAYLOAD["arm"]:
        obj = import_obj(record["obj"], record["name"])
        material = bpy.data.materials.new(record["name"])
        material.use_nodes = True
        node = material.node_tree.nodes["Principled BSDF"]
        node.inputs["Base Color"].default_value = tuple(record["rgb"]) + (1.0,)
        node.inputs["Metallic"].default_value = 0.0
        node.inputs["Roughness"].default_value = 0.6
        obj.data.materials.append(material)
        arm[record["name"]] = obj

    camera = scene.camera
    if camera is None:
        raise RuntimeError("kitchen blend has no camera")
    for frame in PAYLOAD["frames"]:
        number = int(frame["frame"])
        assign_matrix(cubes["t_stem"], frame["stem"], number)
        assign_matrix(cubes["t_bar"], frame["bar"], number)
        assign_matrix(camera, frame["camera_blender"], number)
        for name, rows in frame["arm"].items():
            assign_matrix(arm[name], rows, number)
    destination = PAYLOAD["destination"]
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=destination)
    print(f"event=kitchen_blend_wrote path={destination} frames={len(PAYLOAD['frames'])}", flush=True)


if __name__ == "__main__":
    main()
