"""Add place_t empties to an open room blend and save a setup copy.

The room file is not overwritten. Move these empties in Blender:

- place_t_base: Franka base. Z rotation is yaw. Scale sizes the arm.
- place_t_t: the T. Scale sizes the T.
- place_t_goal: the mark on the support.

The arm and T meshes are parented to those empties, so they follow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main() -> None:
    manifest = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    _empty("place_t_base", manifest["base"], manifest["base_yaw"], manifest.get("arm_scale", 1.0), "ARROWS", 0.2)
    _empty("place_t_goal", manifest["goal"], manifest["goal_yaw"], 1.0, "SPHERE", 0.05)
    _empty("place_t_t", manifest["tee"], manifest["goal_yaw"], manifest.get("t_scale", 1.0), "CUBE", 0.04)
    _parent_mesh(manifest["arm_obj"], "place_t_base", (0.75, 0.75, 0.78, 1.0))
    _parent_mesh(manifest["tee_obj"], "place_t_t", (0.8, 0.1, 0.08, 1.0))
    destination = Path(manifest["out"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination), copy=True)
    print(f"event=place_setup_blend path={destination}", flush=True)


def _empty(name: str, location: list[float], yaw: float, scale: float, display: str, size: float):
    existing = bpy.data.objects.get(name)
    if existing is not None:
        return existing
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = display
    empty.empty_display_size = size
    empty.location = Vector(location)
    empty.rotation_euler = (0.0, 0.0, float(yaw))
    empty.scale = (float(scale), float(scale), float(scale))
    bpy.context.scene.collection.objects.link(empty)
    return empty


def _parent_mesh(path: str, parent_name: str, color: tuple[float, float, float, float]) -> None:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    parent = bpy.data.objects[parent_name]
    for obj in set(bpy.data.objects) - before:
        if obj.type != "MESH":
            continue
        obj.parent = parent
        obj.matrix_parent_inverse = parent.matrix_world.inverted()
        material = bpy.data.materials.new(obj.name + "_color")
        material.use_nodes = True
        principled = material.node_tree.nodes.get("Principled BSDF")
        if principled is not None:
            principled.inputs["Base Color"].default_value = color
        obj.data.materials.append(material)


if __name__ == "__main__":
    main()
