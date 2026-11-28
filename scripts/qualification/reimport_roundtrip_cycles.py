"""Import a preserved USDC into a new Blender file and render Cycles.

The camera and Cycles settings come from the Infinigen view record. The USD
file is not modified and no blend is saved.

Invoke with the indoors Python:

    indoors/bin/python scripts/qualification/reimport_roundtrip_cycles.py \
        preserved.usdc infinigen_view.json reimport_cycles.png reimport_report.json
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def _configure_cycles(scene, settings: dict) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = int(settings["samples"])
    scene.cycles.adaptive_min_samples = int(settings["min_samples"])
    scene.cycles.adaptive_threshold = float(settings["adaptive_threshold"])
    scene.cycles.film_exposure = float(settings["exposure"])
    scene.cycles.use_denoising = bool(settings["denoise"])
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    scene.render.resolution_x = int(settings["resolution"][0])
    scene.render.resolution_y = int(settings["resolution"][1])
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def _apply_camera(scene, camera_record: dict):
    camera = scene.camera
    if camera is None:
        cameras = [obj for obj in bpy.data.objects if obj.type == "CAMERA"]
        if not cameras:
            data = bpy.data.cameras.new("camera_0_0")
            camera = bpy.data.objects.new("camera_0_0", data)
            scene.collection.objects.link(camera)
        else:
            camera = cameras[0]
        scene.camera = camera
    camera.matrix_world = Matrix(camera_record["matrix_world"])
    camera.data.lens = float(camera_record["lens_mm"])
    camera.data.sensor_width = float(camera_record["sensor_width_mm"])
    camera.data.sensor_height = float(camera_record["sensor_height_mm"])
    camera.data.sensor_fit = camera_record["sensor_fit"]
    camera.data.clip_start = float(camera_record["clip_start_m"])
    camera.data.clip_end = float(camera_record["clip_end_m"])
    return camera


def _build_world_from_dome(hdr_path: Path, rotation_deg: list[float], intensity: float) -> None:
    """Blender lights from a World shader. The USD sky is a DomeLight, which this import did not convert."""
    world = bpy.data.worlds.new("NishitaDome")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputWorld")
    background = nodes.new("ShaderNodeBackground")
    environment = nodes.new("ShaderNodeTexEnvironment")
    mapping = nodes.new("ShaderNodeMapping")
    coordinates = nodes.new("ShaderNodeTexCoord")
    environment.image = bpy.data.images.load(str(hdr_path), check_existing=True)
    background.inputs["Strength"].default_value = float(intensity)
    mapping.inputs["Rotation"].default_value = tuple(math.radians(float(channel)) for channel in rotation_deg)
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
    links.new(environment.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])


def _world_record() -> dict:
    world = bpy.context.scene.world
    if world is None or not world.use_nodes or world.node_tree is None:
        return {"present": False}
    output = next((node for node in world.node_tree.nodes if node.type == "OUTPUT_WORLD"), None)
    surface = output.inputs["Surface"].links[0].from_node if output and output.inputs["Surface"].is_linked else None
    record = {"present": True, "surface": None if surface is None else surface.type}
    if surface is not None and surface.type == "BACKGROUND":
        color = surface.inputs["Color"]
        record["strength"] = float(surface.inputs["Strength"].default_value)
        record["color_linked"] = bool(color.is_linked)
        if color.is_linked:
            record["color_source"] = color.links[0].from_node.type
            image = getattr(color.links[0].from_node, "image", None)
            record["image"] = None if image is None else image.filepath
    return record


def main() -> None:
    arguments = [Path(item).resolve() for item in sys.argv[1:5]]
    usd_path, view_path, png_path, report_path = arguments
    view = json.loads(view_path.read_text(encoding="utf-8"))
    before = usd_path.stat().st_mtime_ns
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.usd_import(
        filepath=str(usd_path),
        scale=1.0,
        import_cameras=True,
        import_lights=True,
        import_materials=True,
        import_meshes=True,
        import_usd_preview=True,
        create_world_material=True,
        light_intensity_scale=1.0,
        import_textures_mode="IMPORT_NONE",
        relative_path=True,
    )
    scene = bpy.context.scene
    settings = dict(view["infinigen_render_settings"])
    if os.environ.get("SENSOR_SIM_CYCLES_SAMPLES"):
        settings["samples"] = int(os.environ["SENSOR_SIM_CYCLES_SAMPLES"])
    camera = _apply_camera(scene, view["camera"])
    _configure_cycles(scene, settings)
    if len(sys.argv) > 5:
        dome = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8"))["dome"]
        texture = dome["texture"]
        hdr = Path(texture) if Path(texture).is_absolute() else usd_path.parent / texture
        # The equirect bake matches an unrotated Environment Texture. The USD
        # rotateXYZ (90, 0, 90) is the export conversion for that texture, so
        # applying it again in Blender points the sun away from the shades.
        rotation = [0.0, 0.0, 0.0]
        if os.environ.get("SENSOR_SIM_DOME_ROTATION_DEG"):
            rotation = [float(item) for item in os.environ["SENSOR_SIM_DOME_ROTATION_DEG"].split(",")]
        if _world_record().get("present") is not True:
            _build_world_from_dome(hdr, rotation, float(dome["intensity"]))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(png_path)
    lights = []
    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            continue
        lights.append(
            {
                "name": obj.name,
                "blender_type": obj.data.type,
                "energy": float(obj.data.energy),
                "translation_m": [float(obj.matrix_world.to_translation()[index]) for index in range(3)],
            }
        )
    sweep = os.environ.get("SENSOR_SIM_ROTATION_SWEEP")
    if sweep:
        mapping = next(node for node in bpy.context.scene.world.node_tree.nodes if node.type == "MAPPING")
        for index, item in enumerate(sweep.split(";")):
            rotation = [float(channel) for channel in item.split(",")]
            mapping.inputs["Rotation"].default_value = tuple(math.radians(channel) for channel in rotation)
            scene.render.filepath = str(png_path.parent / f"sweep_{index:02d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"event=sky_sweep index={index} rotation_deg={rotation}", flush=True)
    else:
        bpy.ops.render.render(write_still=True)
    if usd_path.stat().st_mtime_ns != before:
        raise SystemExit("reason=usd_modified")
    report = {
        "renderer": "Blender Cycles",
        "usd": str(usd_path),
        "png": str(png_path),
        "usd_mtime_unchanged": True,
        "cycles": settings,
        "camera": view["camera"]["name"],
        "imported_camera": camera.name,
        "camera_origin_m": [float(camera.matrix_world.to_translation()[index]) for index in range(3)],
        "lens_mm": float(camera.data.lens),
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "world": _world_record(),
        "lights": lights,
        "mesh_count": sum(1 for obj in bpy.data.objects if obj.type == "MESH"),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=reimport_cycles meshes={report['mesh_count']} lights={len(lights)} "
        f"png={png_path.name} usd_unchanged=true",
        flush=True,
    )


if __name__ == "__main__":
    main()
