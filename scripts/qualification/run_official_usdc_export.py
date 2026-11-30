"""Run the installed Infinigen USDC exporter on a copy of one scene.blend.

This is the bake-and-write stage of export_infinigen_room.py. Running it
alone leaves the gray dome, the adjust_wattages point lights, and any area
light the USD writer still placed at the origin. The preserve stage repairs
those. Do not treat this script as the finished export.

Invoke with the indoors Python, from any directory:

    /home/cmoore/infinigen_envs/indoors/bin/python scripts/qualification/run_official_usdc_export.py \
        Kitchen_full_33 /path/to/scene.blend /path/to/output

The original blend is not opened in place and is not saved.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

INFINIGEN_ROOT = Path("/home/cmoore/infinigen_src/indoors-stable")
sys.path.insert(0, str(INFINIGEN_ROOT))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import infinigen.tools.export as export  # noqa: E402


def _matrix(value) -> list[list[float]]:
    return [[float(value[row][column]) for column in range(4)] for row in range(4)]


def _safe(name: str) -> str:
    return "".join(character if character.isalnum() or character in "._-" else "_" for character in name)


def _object_dependent(material) -> bool:
    if material is None or not material.use_nodes or material.node_tree is None:
        return False
    for node in material.node_tree.nodes:
        if node.type in {"TEX_COORD", "UVMAP", "NEW_GEOMETRY"} and any(socket.is_linked for socket in node.outputs):
            if node.type != "UVMAP":
                return True
    return False


def _metadata(blend: Path) -> dict:
    scene = bpy.context.scene
    camera = bpy.data.objects.get("camera_0_0") or scene.camera
    world_matrix = camera.matrix_world.copy()
    floor_z = None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or ".floor" not in obj.name:
            continue
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        top = max(float(corner.z) for corner in corners)
        floor_z = top if floor_z is None else max(floor_z, top)
    forward = -world_matrix.to_3x3().col[2]
    lights = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.hide_render:
            continue
        parent = obj.parent.matrix_world if obj.parent is not None else obj.matrix_world
        composed = parent @ obj.matrix_parent_inverse @ obj.matrix_basis
        lights.append(
            {
                "id": _safe(obj.name),
                "name": obj.name,
                "blender_type": obj.data.type,
                "energy": float(obj.data.energy),
                "color": [float(channel) for channel in obj.data.color],
                "origin_m": [float(composed.to_translation()[i]) for i in range(3)],
                "matrix_world": _matrix(composed),
                "reported_origin_m": [float(obj.matrix_world.to_translation()[i]) for i in range(3)],
                "is_portal": bool(getattr(obj.data, "cycles", None) and obj.data.cycles.is_portal),
                "size": float(getattr(obj.data, "size", 0.0)),
                "included": True,
                "reason": "",
            }
        )
    environment = {"type": "constant", "radiance": [0.0, 0.0, 0.0], "reason": "world_missing", "polarization": "unpolarized"}
    world = scene.world
    if world and world.use_nodes and world.node_tree is not None:
        output = next((node for node in world.node_tree.nodes if node.type == "OUTPUT_WORLD"), None)
        surface = output.inputs["Surface"].links[0].from_node if output and output.inputs["Surface"].is_linked else None
        if surface is not None and surface.type == "BACKGROUND":
            strength = float(surface.inputs["Strength"].default_value)
            color_input = surface.inputs["Color"]
            if color_input.is_linked and color_input.links[0].from_node.type == "TEX_SKY":
                environment = {
                    "type": "constant",
                    "radiance": [0.05 * strength, 0.05 * strength, 0.05 * strength],
                    "strength": strength,
                    "reason": "nishita_sky_not_converted_constant_is_not_the_sky",
                    "sky_type": str(getattr(color_input.links[0].from_node, "sky_type", "")),
                    "polarization": "unpolarized",
                }
            else:
                color = [float(color_input.default_value[i]) for i in range(3)]
                environment = {
                    "type": "constant",
                    "color": color,
                    "strength": strength,
                    "radiance": [channel * strength for channel in color],
                    "conversion": "background_color_times_strength",
                    "reason": "",
                    "polarization": "unpolarized",
                }
    return {
        "scene": {"name": blend.parent.name, "source_blend": str(blend), "blender_version": bpy.app.version_string},
        "cameras": [
            {
                "id": camera.name,
                "origin_m": [float(world_matrix.to_translation()[i]) for i in range(3)],
                "forward": [float(forward[i]) for i in range(3)],
                "up": [float(world_matrix.to_3x3().col[1][i]) for i in range(3)],
                "lens_mm": float(camera.data.lens),
                "sensor_width_mm": float(camera.data.sensor_width),
                "sensor_height_mm": float(camera.data.sensor_height),
                "clip_start_m": float(camera.data.clip_start),
                "clip_end_m": float(camera.data.clip_end),
                "resolution": [1280, 720],
                "matrix_world": _matrix(world_matrix),
                "floor_z_m": floor_z,
            }
        ],
        "lights": lights,
        "environment": environment,
    }


def _patch(texture_dir: Path, report: list[dict]) -> None:
    original = export.bake_pass

    def bake_pass(obj, dest, img_size, bake_type, export_usd):
        original(obj, dest, img_size, bake_type, export_usd)
        image = bpy.data.images.get(f"{obj.name}_{bake_type}")
        if image is None:
            report.append({"object": obj.name, "bake_type": bake_type, "bake_status": "no_image"})
            return
        material = obj.material_slots[0].material if obj.material_slots else None
        stem = _safe(material.name if material is not None else obj.name)
        if _object_dependent(material):
            stem = f"{stem}__{_safe(obj.name)}"
        role = {"DIFFUSE": "albedo", "ROUGHNESS": "roughness", "METAL": "metallic", "NORMAL": "normal"}[bake_type]
        destination = texture_dir / f"{stem}_{role}.png"
        image.filepath_raw = str(destination)
        image.file_format = "PNG"
        image.save()
        reopened = bpy.data.images.load(str(destination), check_existing=False)
        report.append(
            {
                "object": obj.name,
                "material": None if material is None else material.name,
                "bake_type": bake_type,
                "role": role,
                "path": destination.name,
                "resolution": [int(reopened.size[0]), int(reopened.size[1])],
                "bake_status": "saved",
                "object_dependent": _object_dependent(material),
            }
        )
        bpy.data.images.remove(reopened)
        print(f"event=bake_saved object={obj.name} role={role} path={destination.name}", flush=True)

    export.bake_pass = bake_pass
    omissions: list[dict] = []

    def apply_all_modifiers(obj):
        try:
            export.realizeInstances(obj)
        except Exception as exc:
            omissions.append({"name": obj.name, "reason": "modifier_apply_failed", "detail": str(exc)})
        for modifier in list(obj.modifiers):
            try:
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.modifier_apply(modifier=modifier.name)
                obj.select_set(False)
            except RuntimeError as exc:
                obj.select_set(False)
                omissions.append({"name": obj.name, "reason": "modifier_apply_failed", "modifier": modifier.name, "detail": str(exc)})

    export.apply_all_modifiers = apply_all_modifiers

    def skip_bake(obj):
        if not obj.data.materials:
            omissions.append({"name": obj.name, "reason": "no_material"})
            return True
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        count = len(evaluated.data.vertices) if getattr(evaluated, "data", None) is not None else len(obj.data.vertices)
        if count == 0:
            omissions.append({"name": obj.name, "reason": "no_vertices_after_eval"})
            return True
        return False

    export.skipBake = skip_bake
    original_delete = export.delete_objects

    def delete_objects():
        collection = bpy.data.collections.get("placeholders")
        if collection is not None:
            for obj in list(collection.all_objects):
                omissions.append({"name": obj.name, "reason": "deleted_placeholder"})
        for name in ("Grid", "atmosphere", "KoleClouds"):
            if bpy.data.objects.get(name) is not None:
                omissions.append({"name": name, "reason": "deleted_placeholder"})
        return original_delete()

    export.delete_objects = delete_objects
    export._sensor_sim_omissions = omissions
    original_run = export.run_blender_export

    def run_blender_export(export_path, fmt, vertex_colors, individual_export):
        if fmt in {"usda", "usdc"}:
            # hide_viewport leaves matrix_world at the origin. The window
            # portals are parented that way. Unhide and update the view layer
            # before the USD writer reads the pose. Width stays the light's
            # size; the window scale is in this matrix.
            stale = 0
            for obj in bpy.data.objects:
                if obj.type != "LIGHT":
                    continue
                parent = obj.parent.matrix_world if obj.parent is not None else obj.matrix_world
                composed = parent @ obj.matrix_parent_inverse @ obj.matrix_basis
                if obj.matrix_world.translation.length <= 1e-4 and composed.translation.length > 1e-4:
                    stale += 1
                    obj.hide_viewport = False
            if stale:
                bpy.context.view_layer.update()
                print(f"event=area_light_refresh stale_origins={stale}", flush=True)
            bpy.ops.wm.usd_export(
                filepath=str(export_path),
                export_textures=True,
                use_instancing=True,
                overwrite_textures=True,
                selected_objects_only=individual_export,
                root_prim_path="/World",
            )
            return None
        return original_run(export_path, fmt, vertex_colors, individual_export)

    export.run_blender_export = run_blender_export
    original_glass = export.create_glass_shader

    def create_glass_shader(node_tree, export_usd):
        original_glass(node_tree, export_usd)
        # The exporter sets Alpha to 0 so glass becomes invisible. OpenUSD
        # Exchange glass uses opacity 0.2, which is what USD should store.
        if export_usd and node_tree.nodes.get("Principled BSDF"):
            node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.2

    export.create_glass_shader = create_glass_shader


def main() -> None:
    room, source, output = sys.argv[1:]
    source = Path(source)
    output = Path(output)
    before = source.stat().st_mtime_ns
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "input"
    temporary.mkdir(parents=True, exist_ok=True)
    copy = temporary / "scene.blend"
    shutil.copy2(source, copy)
    texture_dir = output / "textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(copy))
    metadata = _metadata(source)
    (output / "source_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    scene = bpy.context.scene
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    report: list[dict] = []
    _patch(texture_dir, report)
    original_visibility = {obj.name: bool(obj.hide_render) for obj in bpy.data.objects}
    view_layer_names = {obj.name for obj in bpy.context.view_layer.objects}
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name not in view_layer_names:
            export._sensor_sim_omissions.append({"name": obj.name, "reason": "not_in_view_layer"})
    try:
        export.export_scene(copy, output / "official", format="usdc", image_res=1024, omniverse_export=True)
    finally:
        for name, hidden in original_visibility.items():
            obj = bpy.data.objects.get(name)
            if obj is not None:
                obj.hide_render = hidden
    (output / "bake_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "omissions.json").write_text(json.dumps(export._sensor_sim_omissions, indent=2) + "\n", encoding="utf-8")
    if source.stat().st_mtime_ns != before:
        raise SystemExit("reason=source_blend_modified")
    print(f"event=usdc_export room={room} bakes={len(report)} unchanged=true", flush=True)


if __name__ == "__main__":
    main()
