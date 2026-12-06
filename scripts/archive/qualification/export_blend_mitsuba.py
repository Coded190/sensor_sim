"""Export the already-open blend to Mitsuba XML and record the camera.

Blender loads the blend before this script:

    blender --background scene.blend --python export_blend_mitsuba.py -- scene.xml 150 camera.json

The add-on call matches docs/blender_mitsuba_export.md: Y forward, Z up,
export ids, and ignore only Blender's default gray world. An environment
map is still exported. The frame argument is applied before export so the
camera matches the VisionSIM still.
"""

from __future__ import annotations

import json
import struct
import sys
import traceback
import zlib
from pathlib import Path

import bpy
from bpy_extras.io_utils import axis_conversion

ADDON = "bl_ext.user_default.mitsuba_blender"


def _args() -> tuple[Path, int, Path]:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("missing -- xml frame camera_json")
    xml, frame, camera = argv[argv.index("--") + 1 :]
    return Path(xml), int(frame), Path(camera)


def _write_gray_png(path: Path, image) -> None:
    height, width = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _write_inline_bitmaps(node, directory: Path, counter: list[int]) -> None:
    """Turn in-memory Mitsuba bitmaps into files the XML writer can store.

    RGB-curve exports keep 64 by 2 bitmaps inside the scene dict. This
    Mitsuba build's parser refuses to write those objects. Image textures
    already use a filename and are left alone.
    """
    import mitsuba as mi

    if isinstance(node, dict):
        bitmap = node.get("bitmap")
        if isinstance(bitmap, mi.Bitmap):
            import numpy as np

            counter[0] += 1
            relative = f"textures/inline_{counter[0]:04d}.png"
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.array(bitmap)
            if pixels.ndim == 2:
                pixels = pixels[..., None]
            channel = np.clip(np.rint(np.clip(pixels[..., 0], 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
            _write_gray_png(path, channel)
            node.pop("bitmap")
            node["filename"] = relative
            node["raw"] = True
            print(f"event=inline_bitmap path={relative} shape={list(pixels.shape)}", flush=True)
        elif node.get("type") == "bitmap" and "filename" not in node:
            node.clear()
            node.update({"type": "rgb", "value": [0.5, 0.5, 0.5]})
            print("event=bitmap_replaced_with_gray", flush=True)
        for value in list(node.values()):
            _write_inline_bitmaps(value, directory, counter)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _write_inline_bitmaps(value, directory, counter)


def main() -> None:
    xml, frame, camera_json = _args()
    enabled = bpy.ops.preferences.addon_enable(module=ADDON)
    if "FINISHED" not in set(enabled):
        raise RuntimeError(f"could not enable {ADDON}: {enabled}")
    scene = bpy.context.scene
    scene.frame_set(frame)
    camera = scene.camera
    if camera is None:
        raise RuntimeError("scene has no camera")
    xml.parent.mkdir(parents=True, exist_ok=True)
    if xml.is_file():
        xml.unlink()
    from bl_ext.user_default.mitsuba_blender.io.exporter import SceneConverter

    converter = SceneConverter()
    converter.export_ctx.axis_mat = axis_conversion(to_forward="Y", to_up="Z").to_4x4()
    converter.export_ctx.export_ids = True
    converter.export_ctx.directory = str(xml.parent)
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode="OBJECT")
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), ignore_background=True)
    _write_inline_bitmaps(converter.export_ctx.scene_data, xml.parent, [0])
    converter.dict_to_xml(str(xml))
    matrix = [[float(value) for value in row] for row in camera.matrix_world]
    # Blender's camera looks down its local -Z. Local +Y is up.
    rotation = camera.matrix_world.to_3x3()
    forward = -rotation.col[2]
    up = rotation.col[1]
    payload = {
        "frame": frame,
        "camera_name": camera.name,
        "matrix_world": matrix,
        "origin_m": [float(camera.matrix_world.translation.x), float(camera.matrix_world.translation.y), float(camera.matrix_world.translation.z)],
        "forward": [float(forward.x), float(forward.y), float(forward.z)],
        "up": [float(up.x), float(up.y), float(up.z)],
        "forward_definition": "Blender camera local -Z, expressed in world coordinates",
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "resolution_percentage": int(scene.render.resolution_percentage),
        "xml": str(xml),
    }
    camera_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"event=blend_exported xml={xml} frame={frame} camera={camera.name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
