"""Workbench still of the locked wrist camera. Workbench stays off the GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def main() -> None:
    manifest = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    camera_data = bpy.data.cameras.new("wrist")
    camera_data.angle_x = float(manifest["fov_deg"]) * 3.141592653589793 / 180.0
    camera_data.clip_end = 100.0
    camera = bpy.data.objects.new("wrist", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    origin = Vector(manifest["origin"])
    look = (Vector(manifest["target"]) - origin).normalized()
    up = Vector(manifest["up"]).normalized()
    right = look.cross(up).normalized()
    up = right.cross(look).normalized()
    rotation = Matrix((right, up, -look)).transposed().to_4x4()
    camera.matrix_world = Matrix.Translation(origin) @ rotation
    scene.render.filepath = manifest["out"]
    Path(manifest["out"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"event=wrist_still_frame path={manifest['out']}", flush=True)


if __name__ == "__main__":
    main()
