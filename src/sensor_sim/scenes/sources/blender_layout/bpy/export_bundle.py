"""Extract the visible room meshes, with their shading normals, from one place_t blend.

Run with Blender:

    blender --background --python export_bundle.py -- SCENE.blend OUT_DIR

Every object that Blender would render is exported. Objects above ``TARGET_FACES`` triangles are simplified
with the Decimate modifier. It can fold thin parts over, so an object keeps more triangles until its
surface area and its normals survive. Each visible occurrence keeps its own identity.

``bake_colors.py`` bakes the color of every object. An object of one color keeps its vertices and gets
that color; the others get texture coordinates and an image. The glass faces of an object become
meshes of their own, after all the others.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # Blender does not add the script's folder
from bake_colors import bake

MARKER_PREFIX = "place_t_"
SURFACES = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
TARGET_FACES = 5000
MAX_AREA_CHANGE = 0.03
MAX_WRONG_NORMALS = 0.02


def _is_marker(obj) -> bool:
    """A ``place_t_`` marker or anything parented to one, such as the arm and T previews."""
    while obj is not None:
        if obj.name.startswith(MARKER_PREFIX):
            return True
        obj = obj.parent
    return False


def _world_mesh(obj) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """World-space vertices, normals and triangles. Corners that share a position and a normal share a vertex."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    if mesh is None or not mesh.polygons:
        evaluated.to_mesh_clear()
        return None
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    points = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", points)
    loops = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    corners = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    loop_normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", loop_normals)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    evaluated.to_mesh_clear()

    linear = matrix[:3, :3]
    points = points.reshape(-1, 3) @ linear.T + matrix[:3, 3]
    if np.linalg.det(linear) != 0.0:
        to_world = np.linalg.inv(linear)
    else:  # scaled flat: the cofactors give the same direction and need no inverse
        x, y, z = linear.T
        to_world = np.stack([np.cross(y, z), np.cross(z, x), np.cross(x, y)])
    normals = loop_normals.reshape(-1, 3)[loops] @ to_world
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    keys = np.column_stack([corners, np.round(normals * 1000.0).astype(np.int64)])
    _, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1, 3).astype(np.int32)
    if np.linalg.det(linear) < 0.0:  # a mirrored object winds its faces inward
        faces = faces[:, ::-1]
    return points[corners[first]], normals[first], faces


def _area_and_wrong_normals(vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    """Surface area, and the share of it whose shading normal is more than 60 degrees off the face."""
    corners = vertices[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    double = np.linalg.norm(cross, axis=1)
    cosine = np.einsum("ik,ijk->ij", cross, normals[faces]).mean(axis=1) / np.maximum(double, 1e-30)
    return float(double.sum() / 2.0), float(double[cosine < 0.5].sum() / max(double.sum(), 1e-30))


def _simplified_mesh(obj, full: tuple) -> tuple[tuple, float]:
    """The object with the fewest triangles, from ``TARGET_FACES`` up in doublings, that keeps its surface.

    Also returns the Decimate ratio that gave it, 1 for the full object.
    """
    graph = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    copy = bpy.data.objects.new(f"{obj.name}_simplified", data)
    copy.matrix_world = obj.matrix_world
    bpy.context.scene.collection.objects.link(copy)
    modifier = copy.modifiers.new("decimate", "DECIMATE")
    area, wrong = _area_and_wrong_normals(*full)
    target, best, ratio = TARGET_FACES, full, 1.0
    while target < len(full[2]):
        modifier.ratio = target / len(full[2])
        bpy.context.view_layer.update()
        item = _world_mesh(copy)
        if item is not None:
            new_area, new_wrong = _area_and_wrong_normals(*item)
            if abs(new_area / area - 1.0) <= MAX_AREA_CHANGE and new_wrong <= wrong + MAX_WRONG_NORMALS:
                best, ratio = item, modifier.ratio
                break
        target *= 2
    print(f"event=object_simplified name={obj.name!r} faces={len(full[2])} kept={len(best[2])}", flush=True)
    bpy.data.objects.remove(copy)
    return best, ratio


def _with_uv(item: tuple, corner_uv: np.ndarray) -> tuple:
    """Split the vertices at texture seams. ``corner_uv`` is (triangles, 3, 2)."""
    vertices, normals, faces = item
    flat = corner_uv.reshape(-1, 2)
    keys = np.column_stack([faces.reshape(-1), np.round(flat * 65536.0).astype(np.int64)])
    _, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    old = faces.reshape(-1)[first]
    return vertices[old], normals[old], index.reshape(-1, 3).astype(np.int32), flat[first]


def _part(vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> dict:
    """The given faces with only the vertices they use."""
    used, index = np.unique(faces, return_inverse=True)
    return {
        "vertices": vertices[used],
        "normals": normals[used],
        "faces": index.reshape(-1, 3).astype(np.int32),
        "uv": uv[used],
    }


def _is_solid(vertices: np.ndarray, faces: np.ndarray) -> bool:
    """True for a closed surface with every face outward. Its glass refracts; an open sheet only reflects."""
    _, index = np.unique(np.round(vertices * 1e5).astype(np.int64), axis=0, return_inverse=True)
    corners = index.reshape(-1)[faces]
    corners = corners[(corners != np.roll(corners, 1, axis=1)).all(axis=1)]
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    forward, count = np.unique(edges, axis=0, return_counts=True)
    closed = (count == 1).all() and np.array_equal(forward, np.unique(edges[:, ::-1], axis=0))
    origin = vertices.mean(axis=0)
    a, b, c = (vertices[faces[:, i]] - origin for i in range(3))
    return bool(closed and np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0.0)


def _occurrences():
    # Depsgraph iterator entries expire immediately. Snapshot before bake changes scenes.
    graph = bpy.context.evaluated_depsgraph_get()
    if bpy.context.scene.unit_settings.scale_length != 1:
        raise ValueError("reason=unsupported_units expected=meters")
    records = {}
    for entry in graph.object_instances:
        obj = entry.object.original
        parent = entry.parent.original if entry.parent else None
        if obj.hide_render or _is_marker(obj) or (parent and (parent.hide_render or _is_marker(parent))):
            continue
        if not entry.is_instance and not obj.visible_get():
            continue
        if obj.type in {"EMPTY", "LIGHT", "CAMERA", "ARMATURE", "LATTICE", "SPEAKER", "LIGHT_PROBE"}:
            continue
        if obj.type not in SURFACES:
            raise ValueError(f"reason=unsupported_object name={obj.name} type={obj.type}")
        name = obj.name_full
        if entry.is_instance:
            name = f"{parent.name_full}/{name}/{tuple(entry.persistent_id)}"
        if name in records:
            raise ValueError(f"reason=duplicate_occurrence name={name}")
        records[name] = (obj, entry.matrix_world.copy(), entry.is_instance)
    for name, (obj, matrix, instanced) in sorted(records.items()):
        if not instanced:
            yield name, obj, None
            continue
        graph = bpy.context.evaluated_depsgraph_get()
        data = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
        copy = bpy.data.objects.new("occurrence", data)
        for index, slot in enumerate(obj.material_slots):
            data.materials[index] = slot.material
        bpy.context.scene.collection.objects.link(copy)
        copy.matrix_world = matrix
        bpy.context.view_layer.update()
        if not np.allclose(copy.matrix_world, matrix, atol=1e-5):
            raise ValueError(f"reason=unsupported_shear name={name}")
        yield name, copy, np.asarray(matrix).tolist()
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(data)


def main() -> None:
    blend, destination = sys.argv[sys.argv.index("--") + 1 :]
    bpy.ops.wm.open_mainfile(filepath=blend)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    meshes, glass_parts = [], []
    for name, obj, transform in _occurrences():
        item = _world_mesh(obj)
        if item is None:
            if obj.type == "MESH" and not obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices:
                print(f"event=empty_mesh name={name!r} vertices=0")
                continue
            raise ValueError(f"reason=empty_geometry name={name}")
        source_faces = len(item[2])
        ratio = 1.0
        if source_faces > TARGET_FACES:
            item, ratio = _simplified_mesh(obj, item)
        image, corner_uv, glass = bake(obj, ratio, item[0][item[2]])
        if corner_uv is None:
            vertices, normals, faces = item
            uv = np.full((len(vertices), 2), 0.5)
        else:
            vertices, normals, faces, uv = _with_uv(item, corner_uv)
        opaque = np.ones(len(faces), dtype=bool)
        for number, (mask, material) in enumerate(glass):
            opaque &= ~mask
            part = _part(vertices, normals, faces[mask], uv)
            material["solid"] = _is_solid(part["vertices"], part["faces"])
            glass_parts.append(
                {"name": f"glass:{name}:{number}", "transform": transform, **part, "image": image, "glass": material}
            )
        if opaque.any():
            part = _part(vertices, normals, faces[opaque], uv)
            meshes.append({"name": name, "transform": transform, **part, "image": image, "source_faces": source_faces})
    if not meshes:
        raise SystemExit(f"reason=no_visible_meshes blend={blend}")
    payload = []
    for item in sorted(meshes + glass_parts, key=lambda m: m["name"]):
        stem = "mesh_" + hashlib.sha256(item["name"].encode()).hexdigest()[:20]
        for key in ("vertices", "normals", "faces", "uv", "image"):
            np.save(out / f"{stem}_{key}.npy", item[key])
        payload.append(
            {
                "id": stem,
                "name": item["name"],
                "role": "room",
                "transform": item["transform"],
                "glass": item.get("glass"),
            }
        )
    # The manifest schema needs an arm and a T. The loop renders both from their own files.
    for name, role in (("policy_t", "t"), ("panda_hand", "panda_hand")):
        stem = name
        np.save(out / f"{stem}_vertices.npy", np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]]))
        np.save(out / f"{stem}_normals.npy", np.tile([0.0, 0.0, 1.0], (3, 1)))
        np.save(out / f"{stem}_faces.npy", np.array([[0, 1, 2]], dtype=np.int32))
        payload.append({"id": stem, "name": name, "role": role})
    (out / "extracted.json").write_text(
        json.dumps({"blend": blend, "meshes": payload}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"event=blend_extracted path={out} meshes={len(payload)}", flush=True)


if __name__ == "__main__":
    main()
