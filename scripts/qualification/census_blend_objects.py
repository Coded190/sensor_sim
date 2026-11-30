"""Record every object in a blend. Does not save the file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy


def main() -> None:
    blend = Path(sys.argv[-2])
    destination = Path(sys.argv[-1])
    before = blend.stat().st_mtime_ns
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    view_layer_names = {obj.name for obj in bpy.context.view_layer.objects}
    rows = []
    for obj in bpy.data.objects:
        modifiers = []
        for modifier in obj.modifiers:
            modifiers.append({"name": modifier.name, "type": modifier.type})
        materials = [slot.material.name if slot.material else None for slot in obj.material_slots]
        vertices = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
        polygons = len(obj.data.polygons) if obj.type == "MESH" and obj.data else 0
        evaluated_vertices = vertices
        if obj.type == "MESH":
            try:
                evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                evaluated_vertices = len(evaluated.data.vertices) if evaluated.data else 0
            except RuntimeError:
                evaluated_vertices = vertices
        collections = [collection.name for collection in obj.users_collection]
        rows.append(
            {
                "name": obj.name,
                "type": obj.type,
                "hide_render": bool(obj.hide_render),
                "hide_viewport": bool(obj.hide_viewport),
                "in_view_layer": obj.name in view_layer_names,
                "vertices": vertices,
                "evaluated_vertices": evaluated_vertices,
                "polygons": polygons,
                "materials": materials,
                "modifiers": modifiers,
                "collections": collections,
            }
        )
    payload = {
        "blend": str(blend),
        "mtime_ns_unchanged": blend.stat().st_mtime_ns == before,
        "objects": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"event=blend_census objects={len(rows)} unchanged={payload['mtime_ns_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
