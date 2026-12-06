"""Open one source blend, record the evaluated camera and lights, and do not save it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy


def _matrix(value) -> list[list[float]]:
    return [[float(value[row][column]) for column in range(4)] for row in range(4)]


def _walk(node, depth: int, lines: list[str]) -> None:
    kind = getattr(node, "type", type(node).__name__)
    lines.append(f"{'  ' * depth}{node.name} type={kind}")
    inputs = getattr(node, "inputs", [])
    for socket in inputs:
        default = None
        if hasattr(socket, "default_value") and not socket.is_linked:
            raw = socket.default_value
            default = [float(item) for item in raw] if hasattr(raw, "__len__") and not isinstance(raw, str) else getattr(raw, "real", raw)
            try:
                default = float(default)
            except (TypeError, ValueError):
                pass
        link = socket.links[0].from_node.name if socket.is_linked else None
        lines.append(f"{'  ' * depth}  in {socket.name} linked={link} default={default}")
        if socket.is_linked:
            _walk(socket.links[0].from_node, depth + 1, lines)
    if kind == "TEX_IMAGE" and getattr(node, "image", None) is not None:
        lines.append(f"{'  ' * depth}  image={node.image.name} path={node.image.filepath}")


def _graph(material) -> list[str]:
    lines = [f"material={None if material is None else material.name}"]
    if material is None or not material.use_nodes or material.node_tree is None:
        lines.append("no_node_tree")
        return lines
    output = next((node for node in material.node_tree.nodes if node.type == "OUTPUT_MATERIAL"), None)
    if output is None:
        lines.append("no_material_output")
        return lines
    _walk(output, 0, lines)
    return lines


def main() -> None:
    blend = Path(sys.argv[-2])
    destination = Path(sys.argv[-1])
    before = blend.stat().st_mtime_ns
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    camera = bpy.data.objects.get("camera_0_0") or scene.camera
    evaluated = camera.matrix_world.copy()
    forward = -evaluated.to_3x3().col[2]
    report = {
        "blend": str(blend),
        "mtime_ns_before": before,
        "mtime_ns_after_open": blend.stat().st_mtime_ns,
        "saved": False,
        "scene": scene.name,
        "frame": int(scene.frame_current),
        "engine": scene.render.engine,
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "camera_name": None if camera is None else camera.name,
        "active_camera": None if scene.camera is None else scene.camera.name,
        "camera": None
        if camera is None
        else {
            "matrix_world": _matrix(evaluated),
            "origin_m": [float(evaluated.to_translation()[i]) for i in range(3)],
            "forward": [float(forward[i]) for i in range(3)],
            "lens_mm": float(camera.data.lens),
            "sensor_width_mm": float(camera.data.sensor_width),
            "sensor_height_mm": float(camera.data.sensor_height),
            "clip_start_m": float(camera.data.clip_start),
            "clip_end_m": float(camera.data.clip_end),
        },
        "objects": len(bpy.data.objects),
        "meshes": sum(1 for obj in bpy.data.objects if obj.type == "MESH" and not obj.hide_render),
        "lights": [],
        "world": {"name": None if scene.world is None else scene.world.name, "use_nodes": bool(scene.world and scene.world.use_nodes)},
    }
    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            continue
        world = obj.matrix_world
        report["lights"].append(
            {
                "name": obj.name,
                "type": obj.data.type,
                "energy": float(obj.data.energy),
                "color": [float(channel) for channel in obj.data.color],
                "origin_m": [float(world.to_translation()[i]) for i in range(3)],
                "matrix_world": _matrix(world),
                "size": float(getattr(obj.data, "size", 0.0)),
                "size_y": float(getattr(obj.data, "size_y", 0.0)),
                "shape": str(getattr(obj.data, "shape", "")),
            }
        )
    if scene.world and scene.world.use_nodes:
        report["world"]["graph"] = _graph(scene.world)
    names = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or not obj.material_slots:
            continue
        label = obj.name.lower()
        role = None
        if "wall" in label and "door" not in label:
            role = "wall"
        elif "floor" in label:
            role = "floor"
        elif "door" in label or "louver" in label:
            role = "door"
        if role and role not in names:
            names.append(role)
            report[role] = {"object": obj.name, "vertices": len(obj.data.vertices), "polygons": len(obj.data.polygons), "graph": _graph(obj.material_slots[0].material)}
    mapped = None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.material_slots or obj.material_slots[0].material is None:
            continue
        material = obj.material_slots[0].material
        if material.use_nodes and any(node.type == "TEX_IMAGE" for node in material.node_tree.nodes):
            mapped = obj
            break
    if mapped is not None:
        report["mapped_object"] = {"object": mapped.name, "vertices": len(mapped.data.vertices), "graph": _graph(mapped.material_slots[0].material)}
    report["mtime_ns_unchanged"] = blend.stat().st_mtime_ns == before
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=blend_audit blend={blend.name} camera={report['camera_name']} unchanged={report['mtime_ns_unchanged']}", flush=True)


if __name__ == "__main__":
    main()
