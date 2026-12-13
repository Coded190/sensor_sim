"""The room export: true shading normals, no hidden objects, nothing dropped."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import blender_bin, data_root
from sensor_sim.robots.franka.control import hand_pose, panda_model
from sensor_sim.robots.franka.placement import base_matrix
from sensor_sim.scenes.bundle import bundle_dir, write_bundle, write_colors, write_triangle_ply
from sensor_sim.scenes.check import check_room, check_scene
from sensor_sim.scenes.placement import load_placement
from sensor_sim.scenes.sources.blender_layout import BPY, _blender
from sensor_sim.scenes.support import RoomRaycaster
from sensor_sim.sensors.mitsuba.scene_dict import bsdf_dict
from sensor_sim.sim.start_pose import VIEW_ABOVE_M, VIEW_BEHIND_M, solve_hand, view_joints
from sensor_sim.tasks.place_t.expert import pinch_world
from sensor_sim.tasks.place_t.geometry import stem_axis_world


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


@pytest.mark.parametrize("scene", ["kitchen1", "diningroom", "ultramodern"])
def test_the_tracked_rooms_have_true_normals_and_a_clear_layout(scene):
    report = check_room(scene)
    assert report["passed"] and not report["warnings"], report
    support = load_placement(scene)["support_snap"]["t_position_m"]["mesh"]
    assert support == report["measured"]["surfaces"]["t"]["mesh"]  # mesh ids change at every export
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
base = cube("place_t_base", -4)
preview = cube("arm", -4)  # scenes build parents the previews to the markers
preview.parent = base
cube("hidden_cube", -6).hide_set(True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=80, location=(-10, 0, 0))
bpy.context.object.name = "detailed"
def color(obj, value):
    material = bpy.data.materials.new(obj.name)
    material.use_nodes = True
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*value, 1)
    shader.inputs["Specular IOR Level"].default_value = 0
    obj.data.materials.append(material)
    return material.node_tree, shader
color(bpy.data.objects["mirrored"], (0.5, 0.1, 0.1))
flat = cube("flat", -14, (1, 1, 0))
color(flat, (0.1, 0.5, 0.1))
tree, shader = color(cube("striped", -16), (0, 0, 0))
position = tree.nodes.new("ShaderNodeNewGeometry")
split = tree.nodes.new("ShaderNodeSeparateXYZ")
ramp = tree.nodes.new("ShaderNodeMath")
ramp.operation = "GREATER_THAN"
ramp.inputs[1].default_value = 0.2
tree.links.new(position.outputs["Position"], split.inputs[0])
tree.links.new(split.outputs["Z"], ramp.inputs[0])
tree.links.new(ramp.outputs[0], shader.inputs["Base Color"])  # white above z = 0.2 m, black below
jar = cube("jar", -18)
_, shader = color(jar, (0.9, 0.5, 0.5))
shader.inputs["Transmission Weight"].default_value = 1
shader.inputs["IOR"].default_value = 1.3
color(jar, (0.2, 0.2, 0.2))
jar.data.polygons[0].material_index = 1  # one opaque side, so the glass is open
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
    )
    blend, out = tmp_path / "room.blend", tmp_path / "out"
    run = [str(blender_bin()), "--background", "--python-exit-code", "1", "--python"]
    subprocess.run([*run, str(script), "--", str(blend)], check=True, capture_output=True)
    subprocess.run([*run, str(BPY / "export_bundle.py"), "--", str(blend), str(out)], check=True, capture_output=True)
    records = [item for item in json.loads((out / "extracted.json").read_text())["meshes"] if item["role"] == "room"]
    names = {name for item in records for name in item["name"].removeprefix("joined:").split(",")}
    names.remove("glass:jar:0")
    assert names == {f"small_{i}" for i in range(45)} | {"mirrored", "detailed", "flat", "striped", "jar"}
    glass = [item for item in records if item["glass"]]
    assert [item["name"] for item in glass] == ["glass:jar:0"]
    assert glass[0]["glass"]["ior"] == pytest.approx(1.3) and glass[0]["glass"]["solid"] is False
    red, green, blue = glass[0]["glass"]["tint"]
    assert red > 0.8 and green == pytest.approx(blue) and green < red - 0.1
    assert len(np.load(out / f"{glass[0]['id']}_faces.npy")) == 10
    faces = 0
    for item in records:
        vertices, normals, triangles = (
            np.load(out / f"{item['id']}_{key}.npy") for key in ("vertices", "normals", "faces")
        )
        assert _wrong_share(vertices, normals, triangles) == 0.0
        faces += len(triangles)
        uv, image = np.load(out / f"{item['id']}_uv.npy"), np.load(out / f"{item['id']}_image.npy")
        centers = vertices[triangles].mean(axis=1)
        column, row = (uv[triangles].mean(axis=1) * [1, -1] + [0, 1]).T
        size = np.array(image.shape[:2])
        colors = image[(row * size[0]).astype(int), (column * size[1]).astype(int)]
        for x, expected in ((-2, (0.5, 0.1, 0.1)), (-14, (0.1, 0.5, 0.1)), (0, (0.8, 0.8, 0.8))):
            near = np.abs(centers[:, 0] - x) < 0.6
            np.testing.assert_allclose(colors[near], np.tile(expected, (near.sum(), 1)), atol=0.02)
        top = (np.abs(centers[:, 0] + 16) < 0.6) & (np.abs(centers[:, 2]) > 0.49)
        np.testing.assert_allclose(colors[top, 0], np.where(centers[top, 2] > 0, 0.9, 0.0), atol=0.02)
    assert 49 * 12 + 2500 < faces <= 49 * 12 + 5000  # the sphere was simplified from 25 280 triangles


@pytest.mark.blender
def test_a_failed_blender_script_is_an_error(tmp_path):
    script = tmp_path / "fail.py"
    script.write_text("raise RuntimeError('broken')\n")
    with pytest.raises(subprocess.CalledProcessError):
        _blender("--python", str(script))


def _box(center, size) -> dict:
    low, high = np.asarray(center) - np.asarray(size) / 2, np.asarray(center) + np.asarray(size) / 2
    corners = np.array(
        [[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    )
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return {"vertices": corners, "faces": [[a, b, c] for a, b, c, _ in quads] + [[a, c, d] for a, _, c, d in quads]}


@pytest.mark.parametrize(
    ("side_m", "height_m", "blocked"), [(0.10, 0.16, True), (0.30, 0.16, False), (0.10, 0.05, False)]
)
def test_the_check_finds_what_the_hand_would_hit_even_in_the_table_mesh(side_m, height_m, blocked):
    table = _box([0.5, 0.0, -0.05], [2.0, 2.0, 0.1])
    item = _box([0.5, side_m, height_m / 2], [0.06, 0.06, height_m])
    joined = {
        "id": "joined",
        "vertices": np.concatenate([table["vertices"], item["vertices"]]),
        "faces": table["faces"] + [[index + 8 for index in face] for face in item["faces"]],
    }
    record = {
        "base_position_m": [0.0, 0.0, 0.0],
        "base_yaw_rad": 0.0,
        "t_position_m": [0.45, 0.0, 0.006],
        "goal_position_m": [0.65, 0.0, 0.006],
        "goal_yaw_rad": 0.0,
        "goal_outline_surface_z_m": 0.0,
    }
    tee = {"vertices": [[0.0, 0.0, -0.006], [0.0, 0.0, 0.006]], "yaw": 0.0}
    warnings = check_scene(record, tee, RoomRaycaster([joined]))["warnings"]
    assert ("mesh_in_hand_path meshes=joined" in warnings) == blocked


def _room_start(scene):
    record = load_placement(scene)
    base = base_matrix(record["base_position_m"], record["base_yaw_rad"])
    return record, base, (np.array(record["t_position_m"]), float(record["goal_yaw_rad"]))


@pytest.mark.parametrize("scene", ["kitchen1", "diningroom", "ultramodern"])
def test_every_room_has_a_start_pose_behind_the_t(scene):
    record, base, tee = _room_start(scene)
    view_joints(panda_model(), np.array(record["joints_rad"]), base, *tee)


def test_a_twisted_arm_falls_back_to_a_natural_pose():
    record, base, (position, yaw) = _room_start("diningroom")
    pinch = position - np.append(stem_axis_world(yaw) * VIEW_BEHIND_M, -VIEW_ABOVE_M)
    twisted = np.array([-0.0437, -0.7010, -0.0879, -1.4172, 1.7841, 0.3962, 2.2010])  # fitted to the blend's arm
    with pytest.raises(ClosedLoopError):
        solve_hand(panda_model(), twisted, base, pinch, yaw)
    solved = view_joints(panda_model(), twisted, base, position, yaw)
    assert abs(solved[4]) < 0.5
    assert np.linalg.norm(pinch_world(hand_pose(panda_model(), solved, base)) - pinch) < 1e-3


@pytest.mark.parametrize("scene", ["kitchen1", "diningroom", "ultramodern"])
def test_every_room_mesh_has_a_color(scene):
    bundle = bundle_dir(data_root(), scene)
    colors = json.loads((bundle / "colors.json").read_text())
    manifest = json.loads((bundle / "room_scene_manifest.json").read_text())
    assert set(colors) == {item["id"] for item in manifest["instances"] if item["dynamic_role"] == "room"}
    for color in colors.values():
        if "glass" in color:
            assert set(color["glass"]) == {"tint", "ior", "solid"} and color["glass"]["ior"] > 1.0
            continue
        assert (bundle / color["texture"]).is_file() if "texture" in color else len(color["albedo"]) == 3
    assert len(list((bundle / "textures").iterdir())) == sum("texture" in color for color in colors.values())


@pytest.mark.gpu
def test_room_colors_change_the_room_and_textures_are_the_right_way_up(tmp_path):
    """A wall that is white at the top and black at the bottom, through the writer and the renderer."""
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba.backend import apply_room_colors
    from sensor_sim.sensors.mitsuba.scene_dict import build_scene_dict

    vertices = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    image = np.zeros((64, 64, 3), dtype=np.float32)
    image[:32] = 0.8  # the first row is the top
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=float)  # v counts from the top
    manifest = write_bundle(
        tmp_path, "room", {"wall": (vertices, faces, "room")}, {"wall": np.tile([0.0, -1.0, 0.0], (4, 1))}, {"wall": uv}
    )
    write_colors(tmp_path, "room", {"wall": image})
    scene = build_scene_dict(
        json.loads(manifest.read_text()), manifest.parent, manifest.parent / "geometry", variant="cuda_ad_rgb"
    )
    apply_room_colors(scene, manifest.parent)
    scene["integrator"] = {"type": "path", "max_depth": 2}
    scene["sensor"] = {
        "type": "perspective",
        "fov": 30.0,
        "to_world": mi.ScalarTransform4f().look_at(origin=[0, -3, 0], target=[0, 0, 0], up=[0, 0, 1]),
        "film": {"type": "hdrfilm", "width": 32, "height": 32, "pixel_format": "rgb"},
    }
    render = np.array(mi.render(mi.load_dict(scene), spp=32))
    assert render[4:12].mean() == pytest.approx(0.8, abs=0.05)
    assert render[20:28].mean() == pytest.approx(0.0, abs=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("solid", [True, False])
def test_glass_shows_what_is_behind_it(tmp_path, solid):
    """A tinted pane in front of a white wall: the wall is visible through it, darker by the tint."""
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba.backend import apply_room_colors
    from sensor_sim.sensors.mitsuba.scene_dict import build_scene_dict

    wall = np.array([[-9, 2, -9], [9, 2, -9], [9, 2, 9], [-9, 2, 9]], dtype=float)
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    pane = _box([0.0, 0.0, 0.0], [2.0, 0.1, 2.0]) if solid else {"vertices": wall / [9, -1e9, 9], "faces": quad}
    meshes = {"wall": (wall, quad, "room"), "pane": (pane["vertices"], np.array(pane["faces"]), "room")}
    manifest = write_bundle(tmp_path, "room", meshes)
    images = {"wall": np.full((1, 1, 3), 0.8), "pane": np.zeros((1, 1, 3))}
    write_colors(tmp_path, "room", images, {"pane": {"tint": [0.5, 0.5, 0.5], "ior": 1.5, "solid": solid}})
    scene = build_scene_dict(
        json.loads(manifest.read_text()), manifest.parent, manifest.parent / "geometry", variant="cuda_ad_rgb"
    )
    apply_room_colors(scene, manifest.parent)
    scene["integrator"] = {"type": "path"}
    scene["sensor"] = {
        "type": "perspective",
        "fov": 20.0,
        "to_world": mi.ScalarTransform4f().look_at(origin=[0, -3, 0], target=[0, 0, 0], up=[0, 0, 1]),
        "film": {"type": "hdrfilm", "width": 16, "height": 16, "pixel_format": "rgb"},
    }
    render = np.array(mi.render(mi.load_dict(scene), spp=256)).mean()
    surfaces = 2 if solid else 1
    # White light of radiance 1 around: the pane adds its own reflection of 4 % per surface.
    assert render == pytest.approx(0.8 * 0.5**surfaces, abs=0.12)
