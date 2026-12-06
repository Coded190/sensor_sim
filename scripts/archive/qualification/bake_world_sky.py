"""Bake the copied blend's world sky to an equirectangular HDR. Does not open the original blend."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

copy = Path(sys.argv[-2])
destination = Path(sys.argv[-1])
bpy.ops.wm.open_mainfile(filepath=str(copy))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = 16
scene.camera.data.type = "PANO"
scene.camera.data.panorama_type = "EQUIRECTANGULAR"
scene.render.resolution_x = 512
scene.render.resolution_y = 256
scene.render.image_settings.file_format = "HDR"
scene.render.filepath = str(destination)
for obj in bpy.data.objects:
    if obj.type == "MESH":
        obj.hide_render = True
bpy.ops.render.render(write_still=True)
print(f"event=world_hdr bytes={destination.stat().st_size}", flush=True)
