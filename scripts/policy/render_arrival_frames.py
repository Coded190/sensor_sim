"""Time eight Cycles frames of the open blend. Run with Blender 5.

    blender --background --python scripts/policy/render_arrival_frames.py -- SCENE.blend OUT.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy


def enable_gpu() -> str:
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for device_type in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = device_type
        except TypeError:
            continue
        preferences.get_devices()
        used = False
        for device in preferences.devices:
            device.use = device.type != "CPU"
            used = used or device.use
        if used:
            return device_type.lower()
    return "cpu"


def main() -> None:
    blend, destination = sys.argv[sys.argv.index("--") + 1 :]
    bpy.ops.wm.open_mainfile(filepath=blend)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    device = enable_gpu()
    scene.cycles.device = "GPU" if device != "cpu" else "CPU"
    if scene.camera is None:
        camera = bpy.data.cameras.new("arrival")
        camera_object = bpy.data.objects.new("arrival", camera)
        scene.collection.objects.link(camera_object)
        camera_object.location = (0.0, -2.0, 1.5)
        camera_object.rotation_euler = (1.1, 0.0, 0.0)
        scene.camera = camera_object
    folder = str(Path(destination).parent)
    scene.render.image_settings.file_format = "PNG"
    times = []
    stereo_times = []
    origin = scene.camera.location.copy()
    for frame in range(1, 9):
        scene.frame_set(frame)
        scene.camera.location = origin
        scene.render.filepath = f"{folder}/eye_a_{frame:04d}.png"
        started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        times.append(time.perf_counter() - started)
        scene.camera.location = origin
        scene.camera.location.x += 0.065
        scene.render.filepath = f"{folder}/eye_b_{frame:04d}.png"
        started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        stereo_times.append(time.perf_counter() - started)
        print(
            f"event=sensor_frame frame={frame} seconds={times[-1]:.6g} stereo_seconds={stereo_times[-1]:.6g} device={device}",
            flush=True,
        )
    payload = {
        "sensor": "stereo",
        "version": "fast",
        "renderer": "visionsim_cycles",
        "device": device,
        "frame_seconds": [left + right for left, right in zip(times, stereo_times)],
        "eye_seconds": times,
        "spp": 32,
        "resolution": 512,
    }
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(f"event=sensor_benchmark_file path={destination}", flush=True)


if __name__ == "__main__":
    main()
