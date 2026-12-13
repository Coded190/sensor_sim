"""The room export: true shading normals, no hidden objects, nothing dropped."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from sensor_sim.paths import blender_bin, data_root
from sensor_sim.scenes.bundle import bundle_dir, write_bundle, write_triangle_ply
from sensor_sim.scenes.sources.blender_layout import BPY
from sensor_sim.sensors.mitsuba.scene_dict import bsdf_dict


def _read_ply(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, normals and faces of the layout that ``write_triangle_ply`` writes."""
    blob = path.read_bytes()
    start = blob.index(b"end_header\n") + len(b"end_header\n")
    header = blob[:start].decode("ascii").splitlines()
    vertices, faces = (int(line.split()[-1]) for line in header if line.startswith("element"))
    table = np.frombuffer(blob, "<f4", vertices * 8, start).reshape(-1, 8)
    records = np.frombuffer(blob, np.dtype([("n", "u1"), ("v", "<i4", 3)]), faces, start + vertices * 32)
    return table[:, :3], table[:, 3:6], records["v"]


def _wrong_share(vertices, normals, faces) -> float:
    """Share of the area whose shading normal is more than 60 degrees off its face."""
    corners = vertices[faces].astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    double = np.linalg.norm(cross, axis=1)
    cosine = np.einsum("ik,ijk->ij", cross, normals[faces]).mean(axis=1) / np.maximum(double, 1e-30)
    return float(double[cosine < 0.5].sum() / double.sum())


WALL_AND_CEILING = (
    np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 2], [1, 0, 2]], dtype=float),
    np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
)


def test_a_mesh_without_normals_gets_the_direction_of_each_face(tmp_path):
    write_triangle_ply(tmp_path / "mesh.ply", *WALL_AND_CEILING)
    vertices, normals, faces = _read_ply(tmp_path / "mesh.ply")
    assert _wrong_share(vertices, normals, faces) == 0.0
    np.testing.assert_allclose(normals[faces[0]], [[0, -1, 0]] * 3, atol=1e-6)  # wall
    np.testing.assert_allclose(normals[faces[1]], [[0, 0, -1]] * 3, atol=1e-6)  # ceiling, not +z


def test_a_bundle_keeps_given_normals_is_two_sided_and_removes_old_meshes(tmp_path):
    vertices, faces = WALL_AND_CEILING
    given = np.tile([3.0, 0.0, 0.0], (len(vertices), 1))
    roles = {"wall": "room", "hand": "panda_hand", "tee": "t"}
    write_bundle(tmp_path, "room", {"old": (vertices, faces, "room")})
    manifest = write_bundle(
        tmp_path, "room", {name: (vertices, faces, role) for name, role in roles.items()}, {"wall": given}
    )
    geometry = manifest.parent / "geometry"
    assert sorted(path.name for path in geometry.iterdir()) == [f"proto_{name}.ply" for name in sorted(roles)]
    np.testing.assert_allclose(_read_ply(geometry / "proto_wall.ply")[1], np.tile([1.0, 0.0, 0.0], (6, 1)))
    material = json.loads(manifest.read_text())["materials"][0]
    assert bsdf_dict(material, manifest.parent)["type"] == "twosided"
    assert bsdf_dict({**material, "two_sided": False}, manifest.parent)["type"] == "diffuse"


@pytest.mark.parametrize("scene", ["diningroom", "ultramodern"])
def test_the_tracked_rooms_have_true_normals(scene):
    meshes = sorted((bundle_dir(data_root(), scene) / "geometry").glob("*.ply"))
    assert meshes
    for path in meshes:
        assert np.isfinite(_read_ply(path)[1]).all()
    joined = [_read_ply(path) for path in meshes]
    offsets = np.cumsum([0] + [len(item[0]) for item in joined[:-1]])
    vertices, normals = (np.concatenate([item[i] for item in joined]) for i in (0, 1))
    faces = np.concatenate([item[2] + offset for item, offset in zip(joined, offsets, strict=True)])
    assert _wrong_share(vertices, normals, faces) < 0.02


@pytest.mark.blender
def test_the_blender_export_drops_hidden_objects_and_nothing_else(tmp_path):
    script = tmp_path / "make.py"
    script.write_text(
        """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
def cube(name, x, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
    bpy.context.object.name = name
    bpy.context.object.scale = scale
    return bpy.context.object
for i in range(45):
    cube(f"small_{i}", 2 * i)
cube("mirrored", -2, (-1, 1, 1))
cube("place_t_base", -4)
cube("hidden_cube", -6).hide_set(True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=80, location=(-10, 0, 0))
bpy.context.object.name = "detailed"
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
    )
    blend, out = tmp_path / "room.blend", tmp_path / "out"
    run = [str(blender_bin()), "--background", "--python-exit-code", "1", "--python"]
    subprocess.run([*run, str(script), "--", str(blend)], check=True, capture_output=True)
    subprocess.run([*run, str(BPY / "export_bundle.py"), "--", str(blend), str(out)], check=True, capture_output=True)
    records = [item for item in json.loads((out / "extracted.json").read_text())["meshes"] if item["role"] == "room"]
    names = {name for item in records for name in item["name"].removeprefix("joined:").split(",")}
    assert names == {f"small_{i}" for i in range(45)} | {"mirrored", "detailed"}
    faces = 0
    for item in records:
        vertices, normals, triangles = (
            np.load(out / f"{item['id']}_{key}.npy") for key in ("vertices", "normals", "faces")
        )
        assert _wrong_share(vertices, normals, triangles) == 0.0
        faces += len(triangles)
    assert 46 * 12 + 2500 < faces <= 46 * 12 + 5000  # the sphere was simplified from 25 280 triangles
