"""Export one Infinigen blend for the pipeline snapshots.

OBJ folders match ``infinigen_package.build_package``: rotation is baked, translation
is left on the blend matrix, and vertices are stored as official Y-up
``(blender_x, blender_z, -blender_y)``. USD is the file Isaac loads. This script
does not save the blend.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def _matrix(value) -> list[list[float]]:
    return [[float(value[row][column]) for column in range(4)] for row in range(4)]


def _sanitize(name: str) -> str:
    return name.replace("/", "_").replace(".", "_").replace(" ", "_")


def _principled_kd(material) -> list[float]:
    if material is None or not material.use_nodes or material.node_tree is None:
        return [0.6, 0.6, 0.6]
    for node in material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            color = node.inputs["Base Color"].default_value
            return [float(color[0]), float(color[1]), float(color[2])]
    return [0.6, 0.6, 0.6]


def _linked_image(socket):
    if socket is None or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node.image
    if node.type == "NORMAL_MAP":
        return _linked_image(node.inputs.get("Color"))
    return None


def _save_image(image, directory: Path) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    stem = "".join(character if character.isalnum() or character in "._-" else "_" for character in image.name)
    destination = directory / f"{stem}.png"
    if not destination.is_file():
        image.filepath_raw = str(destination)
        image.file_format = "PNG"
        image.save()
    return destination.name


def _material_maps(material, directory: Path) -> dict:
    maps = {}
    if material is None or not material.use_nodes or material.node_tree is None:
        return maps
    principled = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if principled is None:
        return maps
    roles = {"Base Color": "map_Kd", "Roughness": "map_Pr", "Normal": "map_Kn"}
    for socket_name, key in roles.items():
        image = _linked_image(principled.inputs.get(socket_name))
        if image is None:
            continue
        maps[key] = _save_image(image, directory)
    return maps


def _write_obj(path: Path, vertices, normals, uvs, faces, materials: list[str], material_maps: dict, kd: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# pipeline snapshot obj 2", "mtllib export.mtl"]
    for vertex in vertices:
        lines.append(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}")
    for uv in uvs:
        lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
    for normal in normals:
        lines.append(f"vn {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}")
    current = None
    for material_index, polygon in faces:
        name = materials[material_index] if material_index < len(materials) else "default"
        if name != current:
            lines.append(f"usemtl {name}")
            current = name
        tokens = []
        for vertex_index, uv_index, normal_index in polygon:
            if uv_index is None:
                tokens.append(f"{vertex_index}//{normal_index}")
            else:
                tokens.append(f"{vertex_index}/{uv_index}/{normal_index}")
        # Triangulate so Mitsuba does not reject a long face line.
        if len(tokens) >= 3:
            for offset in range(1, len(tokens) - 1):
                lines.append(f"f {tokens[0]} {tokens[offset]} {tokens[offset + 1]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mtl_lines = ["# pipeline snapshot mtl 2"]
    for name in materials or ["default"]:
        color = kd.get(name, [0.6, 0.6, 0.6])
        mtl_lines.append(f"newmtl {name}")
        mtl_lines.append(f"Kd {color[0]:.6f} {color[1]:.6f} {color[2]:.6f}")
        mtl_lines.append("Pr 0.500000")
        mtl_lines.append("Pm 0.000000")
        mtl_lines.append("Ni 1.500000")
        mtl_lines.append("d 1.000000")
        for key, filename in material_maps.get(name, {}).items():
            mtl_lines.append(f"{key} {filename}")
    (path.parent / "export.mtl").write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")


def _export_mesh(obj, root: Path, depsgraph) -> dict | None:
    if obj.type != "MESH" or obj.hide_render or obj.data is None:
        return None
    if "bbox_placeholder" in obj.name or obj.name.startswith("hoof_parent"):
        return None
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) < 3 or len(mesh.polygons) < 1:
            return None
        rotation = obj.matrix_world.to_3x3()
        coordinates = [rotation @ vertex.co for vertex in mesh.vertices]
        normal_matrix = rotation.inverted().transposed()
        normals = [normal_matrix @ vertex.normal for vertex in mesh.vertices]
        exported = [(point.x, point.z, -point.y) for point in coordinates]
        exported_normals = []
        for normal in normals:
            length = normal.length
            if length > 1e-12:
                normal = normal / length
            exported_normals.append((normal.x, normal.z, -normal.y))
        uv_layer = mesh.uv_layers.active
        uvs = []
        faces = []
        for polygon in mesh.polygons:
            corners = []
            for loop_index, vertex_index in zip(polygon.loop_indices, polygon.vertices):
                uv_index = None
                if uv_layer is not None:
                    uv = uv_layer.data[loop_index].uv
                    uvs.append((float(uv.x), float(uv.y)))
                    uv_index = len(uvs)
                corners.append((int(vertex_index) + 1, uv_index, int(vertex_index) + 1))
            faces.append((int(polygon.material_index), corners))
        materials = []
        kd = {}
        material_maps = {}
        folder = _sanitize(obj.name)
        destination = root / folder / f"{folder}.obj"
        texture_count = 0
        for slot in obj.material_slots:
            material = slot.material
            name = "default" if material is None else material.name.replace(" ", "_")
            materials.append(name)
            kd[name] = _principled_kd(material)
            maps = _material_maps(material, destination.parent)
            material_maps[name] = maps
            texture_count += len(maps)
        _write_obj(destination, exported, exported_normals, uvs, faces, materials or ["default"], material_maps, kd)
        world = [point for point in coordinates]
        min_z = min(point.z for point in world)
        return {"name": obj.name, "vertices": len(exported), "faces": len(faces), "min_z": float(min_z), "texture_maps": texture_count}
    finally:
        evaluated.to_mesh_clear()


def _camera_record(scene) -> dict:
    cameras = [obj for obj in bpy.data.objects if obj.type == "CAMERA" and obj.name.endswith("_0")]
    if not cameras:
        raise RuntimeError("reason=missing_camera")
    obj = cameras[0]
    matrix = obj.matrix_world
    origin = [float(matrix[row][3]) for row in range(3)]
    forward = [-float(matrix[row][2]) for row in range(3)]
    length = sum(value * value for value in forward) ** 0.5
    forward = [value / length for value in forward]
    camera = obj.data
    return {
        "name": obj.name,
        "matrix_world": _matrix(matrix),
        "origin_m": origin,
        "forward": forward,
        "lens_mm": float(camera.lens),
        "sensor_width_mm": float(camera.sensor_width),
        "sensor_height_mm": float(camera.sensor_height),
        "clip_start_m": float(camera.clip_start),
        "clip_end_m": float(camera.clip_end),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
    }


def main() -> None:
    blend = sys.argv[sys.argv.index("--") + 1]
    output = Path(sys.argv[sys.argv.index("--") + 2])
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=blend)
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    exported = []
    floor = None
    for obj in bpy.data.objects:
        record = _export_mesh(obj, output / "obj", depsgraph)
        if record is None:
            continue
        exported.append(record)
        floor = record["min_z"] if floor is None else min(floor, record["min_z"])
        print(f"event=obj name={record['name']} vertices={record['vertices']} faces={record['faces']} textures={record['texture_maps']}", flush=True)
    usd = output / "room_z_up.usd"
    bpy.ops.wm.usd_export(
        filepath=str(usd),
        export_animation=False,
        selected_objects_only=False,
        export_textures=True,
        generate_preview_surface=True,
        convert_orientation=True,
        export_global_forward_selection="NEGATIVE_Z",
        export_global_up_selection="Z",
        convert_scene_units="METERS",
        meters_per_unit=1.0,
    )
    camera = _camera_record(scene)
    camera["floor_z_m"] = floor
    report = {
        "blend": blend,
        "usd": str(usd),
        "usd_bytes": usd.stat().st_size if usd.is_file() else 0,
        "export_textures": True,
        "texture_maps": sum(item["texture_maps"] for item in exported),
        "objects": len(exported),
        "floor_z_m": floor,
        "camera": camera,
    }
    (output / "export_report.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"event=export_done objects={len(exported)} floor_z_m={floor} usd_bytes={report['usd_bytes']}", flush=True)


if __name__ == "__main__":
    main()
