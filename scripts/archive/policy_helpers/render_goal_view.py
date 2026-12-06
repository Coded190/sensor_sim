"""One Cycles frame from the measured base, looking at the mark.

    blender --background --python scripts/policy/render_goal_view.py -- SCENE.blend OUT.png X Y Z LOOKX LOOKY LOOKZ
"""

from __future__ import annotations

import sys

import bpy
from mathutils import Vector


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    blend, destination = args[0], args[1]
    eye = Vector(tuple(float(value) for value in args[2:5]))
    look = Vector(tuple(float(value) for value in args[5:8]))
    bpy.ops.wm.open_mainfile(filepath=blend)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.device = "GPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type != "CPU"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    camera = bpy.data.cameras.new("goal")
    camera_object = bpy.data.objects.new("goal", camera)
    scene.collection.objects.link(camera_object)
    camera_object.location = eye
    direction = look - eye
    camera_object.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera_object
    scene.render.filepath = destination
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print(f"event=goal_view path={destination}", flush=True)


if __name__ == "__main__":
    main()
