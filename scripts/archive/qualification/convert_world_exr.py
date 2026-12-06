"""Write the Nishita Radiance HDR as an OpenEXR next to itself. Does not change the HDR."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

source = Path(sys.argv[1]).resolve()
destination = Path(sys.argv[2]).resolve()
image = bpy.data.images.load(str(source), check_existing=False)
image.colorspace_settings.name = "Non-Color"
scene = bpy.context.scene
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "32"
image.save_render(str(destination))
print(f"event=world_exr bytes={destination.stat().st_size} size={list(image.size)}", flush=True)
