"""Profile one Kitchen_full_33 stereo pair the way the timing script renders it.

The production stereo clock is ``stereo`` in ``run_kitchen_polarization.py``.
That script calls ``bpy.ops.render.render`` twice after the same local-camera
shift as ``BlenderService.exposed_offset_camera``. It does not call
``exposed_configure_render``, so it never selects OptiX.

This process renders frame 2 twice: once with the devices left as the stereo
script leaves them, then once after enabling OptiX the way VisionSim does.
SmolVLA is not loaded. The pair clock starts after ``frame_set``.

    tools/blender-4.5.9-linux-x64/blender -b --python scripts/qualification/profile_kitchen_stereo.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path("/home/cmoore/sensor_sim")
BLEND = ROOT / "dataset/qualification/polarization_kitchen/kitchen_wrist.blend"
OUT = ROOT / "dataset/qualification/polarization_kitchen/stereo_profile"


def scene_stats(scene) -> dict:
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH" and obj.data]
    polygons = sum(len(obj.data.polygons) for obj in meshes)
    cycles = scene.cycles
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.refresh_devices()
    return {
        "mesh_objects": len(meshes),
        "polygons": polygons,
        "cycles_device": cycles.device,
        "compute_device_type": preferences.compute_device_type,
        "devices": [
            {"name": device.name, "type": device.type, "use": bool(device.use)}
            for device in preferences.devices
        ],
        "samples": int(cycles.samples),
        "use_denoising": bool(cycles.use_denoising),
        "denoising_use_gpu": bool(getattr(cycles, "denoising_use_gpu", False)),
        "use_adaptive_sampling": bool(cycles.use_adaptive_sampling),
        "adaptive_threshold": float(cycles.adaptive_threshold),
        "max_bounces": int(cycles.max_bounces),
        "diffuse_bounces": int(cycles.diffuse_bounces),
        "glossy_bounces": int(cycles.glossy_bounces),
        "transmission_bounces": int(cycles.transmission_bounces),
        "transparent_max_bounces": int(cycles.transparent_max_bounces),
        "use_persistent_data": bool(scene.render.use_persistent_data),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
    }


def enable_optix(scene) -> None:
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.refresh_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    preferences.compute_device_type = "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.denoising_use_gpu = True


def render_pair(scene, camera, label: str) -> dict:
    scene.frame_set(2)
    bpy.context.view_layer.update()
    base = camera.matrix_world.copy()
    eyes = {}
    started = time.perf_counter()
    for name, offset in (("left", (-0.0325, 0.0, 0.0)), ("right", (0.0325, 0.0, 0.0))):
        camera.matrix_world = base.copy()
        camera.location += camera.matrix_world.to_3x3() @ Vector(offset)
        bpy.context.view_layer.update()
        path = OUT / f"{label}_{name}.png"
        scene.render.filepath = str(path)
        print(f"event=eye_begin label={label} eye={name}", flush=True)
        eye_started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        seconds = time.perf_counter() - eye_started
        eyes[name] = seconds
        print(f"event=eye_end label={label} eye={name} seconds={seconds:.4f}", flush=True)
    pair = time.perf_counter() - started
    print(f"event=pair label={label} seconds={pair:.4f}", flush=True)
    return {"pair_seconds": pair, "eyes": eyes, "devices": scene_stats(scene)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    opened = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    open_seconds = time.perf_counter() - opened
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 512
    scene.render.resolution_y = 288
    scene.render.image_settings.file_format = "PNG"
    print(f"event=blend_open seconds={open_seconds:.4f}", flush=True)
    print("event=devices_before " + json.dumps(scene_stats(scene)), flush=True)
    persistent_only = "--optix-persistent" in sys.argv
    before = None if persistent_only else render_pair(scene, scene.camera, "as_stereo_script")
    enable_optix(scene)
    if persistent_only:
        scene.render.use_persistent_data = True
    print("event=devices_optix " + json.dumps(scene_stats(scene)), flush=True)
    after = render_pair(scene, scene.camera, "optix_persistent" if persistent_only else "optix")
    report = {
        "definition": "Frame 2 only. Pair time starts after frame_set and includes both bpy.ops.render.render calls. as_stereo_script leaves the Cycles device untouched. optix enables OPTIX and GPU denoising, then renders the same pair in the same process.",
        "blend_open_seconds": open_seconds,
        "as_stereo_script": before,
        "optix": after,
    }
    name = "profile_optix_persistent.json" if persistent_only else "profile.json"
    (OUT / name).write_text(json.dumps(report, indent=2) + "\n")
    print(f"event=stereo_profile wrote {name}", flush=True)


if __name__ == "__main__":
    main()
