"""Workbench render of the fitted arm in a setup blend, seen from -X, to check the joint fit by eye.

Run with Blender:

    blender --background SETUP.blend --python fit_check.py -- FITTED_ARM.obj OUT_PREFIX

The blend is not saved. Writes ``OUT_PREFIX.png``.
"""

import sys

import bpy
from mathutils import Vector


def main() -> None:
    arm_obj, out_prefix = sys.argv[sys.argv.index("--") + 1 :]
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "OBJECT"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_prefix
    bpy.data.objects["place_t_base"].hide_render = True
    bpy.data.objects["place_t_t"].color = (0.72, 0.40, 0.12, 1.0)
    if bpy.data.objects.get("place_t_goal") is not None:
        bpy.data.objects["place_t_goal"].color = (0.15, 0.55, 0.28, 1.0)
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=arm_obj, forward_axis="Y", up_axis="Z")
    for obj in set(bpy.data.objects) - before:
        if obj.type == "MESH":
            obj.color = (0.62, 0.68, 0.74, 1.0)
    camera_data = bpy.data.cameras.new("fit_check")
    camera_data.lens = 32
    camera = bpy.data.objects.new("fit_check", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    eye = Vector((-3.8, -0.16, 1.15))
    target = Vector((-2.33, -0.16, 0.35))
    camera.location = eye
    camera.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)
    print("event=fit_check_render", flush=True)


if __name__ == "__main__":
    main()
