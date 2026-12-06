"""Dump marker validity for one blend. Used by the setup validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main() -> None:
    destination = Path(sys.argv[sys.argv.index("--") + 1])
    scene = bpy.context.scene
    names = ("place_t_base", "place_t_t", "place_t_goal")
    markers = {}
    valid = True
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or obj.data is None or len(obj.data.vertices) < 3:
            valid = False
            markers[name] = {"present": False}
            continue
        loc, rot, scale = obj.matrix_world.decompose()
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        low = [min(corner[axis] for corner in corners) for axis in range(3)]
        high = [max(corner[axis] for corner in corners) for axis in range(3)]
        markers[name] = {
            "present": True,
            "verts": len(obj.data.vertices),
            "location": [loc.x, loc.y, loc.z],
            "yaw": rot.to_euler("XYZ").z,
            "scale": [scale.x, scale.y, scale.z],
            "bbox_min": low,
            "bbox_max": high,
        }
    payload = {
        "valid": valid and all(item.get("present") for item in markers.values()),
        "gravity": [float(scene.gravity.x), float(scene.gravity.y), float(scene.gravity.z)],
        "use_gravity": bool(getattr(scene, "use_gravity", True)),
        "markers": markers,
    }
    destination.write_text(json.dumps(payload), encoding="utf-8")
    print(f"event=place_setup_inspect valid={int(payload['valid'])} path={bpy.data.filepath}", flush=True)


if __name__ == "__main__":
    main()
