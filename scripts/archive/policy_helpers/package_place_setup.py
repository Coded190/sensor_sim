"""Make each setup blend self-contained and visibly editable.

The arm mesh becomes ``place_t_base``, the T mesh becomes ``place_t_t``, and a
red marker mesh becomes ``place_t_goal``. Textures already stored in the blend
are packed again. The original room blends are not opened.

    blender -b setup/kitchen1.blend --python scripts/policy/package_place_setup.py
"""

from __future__ import annotations

import bpy
from mathutils import Matrix, Vector


def main() -> None:
    _promote("arm", "place_t_base")
    _promote("tee", "place_t_t")
    _goal_mesh()
    _pack()
    bpy.ops.wm.save_mainfile()
    base = bpy.data.objects["place_t_base"]
    tee = bpy.data.objects["place_t_t"]
    goal = bpy.data.objects["place_t_goal"]
    unpacked = [
        image.name
        for image in bpy.data.images
        if image.source == "FILE" and image.filepath and image.packed_file is None
    ]
    print(
        f"event=place_setup_pack base_verts={len(base.data.vertices)} t_verts={len(tee.data.vertices)} "
        f"goal_verts={len(goal.data.vertices)} unpacked={len(unpacked)}",
        flush=True,
    )
    if unpacked:
        raise SystemExit(f"reason=unpacked_images names={','.join(unpacked[:8])}")
    if base.type != "MESH" or tee.type != "MESH" or goal.type != "MESH":
        raise SystemExit("reason=marker_not_mesh")


def _promote(child_name: str, marker_name: str) -> None:
    child = bpy.data.objects.get(child_name)
    marker = bpy.data.objects.get(marker_name)
    if child is None or child.type != "MESH":
        raise SystemExit(f"reason=mesh_missing name={child_name}")
    world = child.matrix_world.copy()
    child.parent = None
    child.matrix_world = world
    if marker is not None and marker != child:
        bpy.data.objects.remove(marker, do_unlink=True)
    child.name = marker_name
    child.hide_set(False)
    child.hide_render = False


def _goal_mesh() -> None:
    marker = bpy.data.objects.get("place_t_goal")
    if marker is not None and marker.type == "MESH" and len(marker.data.vertices) > 20:
        return
    world = marker.matrix_world.copy() if marker is not None else Matrix.Identity(4)
    if marker is not None:
        bpy.data.objects.remove(marker, do_unlink=True)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.01, vertices=32)
    disc = bpy.context.active_object
    disc.matrix_world = world
    bpy.ops.mesh.primitive_cylinder_add(radius=0.008, depth=0.16, vertices=16)
    pin = bpy.context.active_object
    pin.matrix_world = world @ Matrix.Translation(Vector((0.0, 0.0, 0.08)))
    bpy.ops.object.select_all(action="DESELECT")
    disc.select_set(True)
    pin.select_set(True)
    bpy.context.view_layer.objects.active = disc
    bpy.ops.object.join()
    goal = bpy.context.active_object
    goal.name = "place_t_goal"
    material = bpy.data.materials.new("place_t_goal_red")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.85, 0.05, 0.04, 1.0)
        if "Emission Color" in principled.inputs:
            principled.inputs["Emission Color"].default_value = (0.85, 0.05, 0.04, 1.0)
        elif "Emission" in principled.inputs:
            principled.inputs["Emission"].default_value = (0.85, 0.05, 0.04, 1.0)
        if "Emission Strength" in principled.inputs:
            principled.inputs["Emission Strength"].default_value = 1.0
    goal.data.materials.append(material)


def _pack() -> None:
    for image in bpy.data.images:
        if image.source == "FILE" and image.filepath and image.packed_file is None:
            image.pack()
    try:
        bpy.ops.file.pack_all()
    except RuntimeError as exc:
        print(f"event=pack_all_skipped detail={exc}", flush=True)


if __name__ == "__main__":
    main()
