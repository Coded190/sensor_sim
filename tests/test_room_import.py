"""Bundle, USD adapter, and light-conversion checks. These do not load the room blends."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.scene_gen.light_units import classify_area_emitter, classify_point_emitter, constant_background
from sensor_sim.scene_gen.room_bundle import manifest_from_stage, normalize_bundle, write_manifest
from sensor_sim.scene_gen.room_scene_manifest import validate
from sensor_sim.scene_gen.usd_to_mitsuba import (
    DEPOLARIZING,
    POLARIZATION_PLASTIC,
    adapt,
    bsdf_dict,
    classify_surface,
    usd_matrix_to_mitsuba,
    write_triangle_ply,
)


def _authored_stage(directory: Path) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    directory.mkdir(parents=True, exist_ok=True)
    textures = directory / "textures"
    textures.mkdir()
    image = textures / "wall_albedo.png"
    _png(image, (20, 80, 40))
    stage = Usd.Stage.CreateNew(str(directory / "source.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Wall")
    mesh.CreatePointsAttr([(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.0, 0.5, 0.0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.AddTranslateOp().Set(Gf.Vec3d(0.0, 2.0, 0.0))
    primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    primvar.Set([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    material = UsdShade.Material.Define(stage, "/World/Materials/Wall")
    shader = UsdShade.Shader.Define(stage, "/World/Materials/Wall/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    reader = UsdShade.Shader.Define(stage, "/World/Materials/Wall/Texture")
    reader.CreateIdAttr("UsdUVTexture")
    reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(image)))
    diffuse.ConnectToSource(reader.ConnectableAPI(), "rgb")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return directory / "source.usdc"


def _png(path: Path, color: tuple[int, int, int]) -> None:
    from PIL import Image

    image = Image.new("RGB", (8, 8), color)
    image.save(path)


def _metadata() -> dict:
    return {
        "scene": {"name": "fixture", "source_blend": "fixture.blend", "source_sha256": "0" * 64},
        "cameras": [
            {
                "id": "camera_0_0",
                "origin_m": [0.0, 0.0, 1.0],
                "forward": [0.0, 1.0, 0.0],
                "up": [0.0, 0.0, 1.0],
                "lens_mm": 15.0,
                "sensor_width_mm": 32.0,
                "sensor_height_mm": 18.0,
                "resolution": [64, 36],
            }
        ],
        "lights": [],
        "environment": {"type": "constant", "radiance": [0.2, 0.2, 0.2], "reason": "fixture"},
    }


def test_origin_area_light_is_kept():
    origin = classify_area_emitter(np.pi, shape="SQUARE", size=1.0, size_y=1.0, scale=(1.0, 1.0, 1.0), two_sided=False, spread_rad=np.pi, position=[0.0, 0.0, 0.0])
    point = classify_point_emitter(4.0 * np.pi, 0.0, [0.0, 0.0, 0.0])
    assert origin["included"] is True
    assert point["included"] is True
    assert point["position"] == [0.0, 0.0, 0.0]


def test_constant_world_preserves_color_and_strength():
    record = constant_background([0.25, 0.5, 0.0], 2.0)
    assert record["radiance"] == pytest.approx([0.5, 1.0, 0.0])
    assert record["strength"] == 2.0
    assert record["conversion"] == "background_color_times_strength"


def test_diffuse_wall_is_depolarizing_and_plastic_is_not():
    assert classify_surface(metallic=0.0, roughness=1.0, transmission=0.0) == DEPOLARIZING
    assert classify_surface(metallic=0.0, roughness=0.4, transmission=0.0) == POLARIZATION_PLASTIC


def test_dome_texture_is_rewritten_beside_the_usdc(tmp_path: Path):
    import os

    from pxr import Sdf, Usd, UsdGeom, UsdLux

    from sensor_sim.scene_gen.room_bundle import rewrite_asset_paths

    source_dir = tmp_path / "official"
    source_dir.mkdir()
    hdr = source_dir / "textures" / "color_204204204.hdr"
    hdr.parent.mkdir()
    hdr.write_bytes(b"hdr")
    usd_path = tmp_path / "bundle" / "scene.usdc"
    usd_path.parent.mkdir()
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    dome = UsdLux.DomeLight.Define(stage, "/World/env_light")
    dome.CreateTextureFileAttr().Set(Sdf.AssetPath("./textures/color_204204204.hdr"))
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(usd_path))
    report = rewrite_asset_paths(reopened, usd_path, usd_path.parent / "textures", [source_dir])
    reopened.GetRootLayer().Save()
    previous = Path.cwd()
    os.chdir(tmp_path)
    try:
        moved = Usd.Stage.Open(str(usd_path))
    finally:
        os.chdir(previous)
    value = UsdLux.DomeLight(moved.GetPrimAtPath("/World/env_light")).GetTextureFileAttr().Get().path
    assert value == "textures/color_204204204.hdr"
    assert (usd_path.parent / value).is_file()
    assert not any(row["reason"] == "missing_file" for row in report)


def test_usd_translation_survives_one_conversion(tmp_path: Path):
    rows = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [4.0, 5.0, 6.0, 1.0]]
    mitsuba = np.asarray(usd_matrix_to_mitsuba(rows))
    assert mitsuba[:3, 3].tolist() == pytest.approx([4.0, 5.0, 6.0])


def test_bundle_move_keeps_texture_and_mitsuba_loads_ply(tmp_path: Path):
    import mitsuba as mi

    source = _authored_stage(tmp_path / "export")
    bundle = tmp_path / "bundle"
    normalize_bundle(source, bundle)
    moved = tmp_path / "moved"
    shutil.copytree(bundle, moved)
    manifest = manifest_from_stage(moved, _metadata())
    write_manifest(moved, manifest)
    reloaded = validate(json.loads((moved / "room_scene_manifest.json").read_text(encoding="utf-8")))
    assert reloaded["stage"]["up_axis"] == "Z"
    assert reloaded["stage"]["meters_per_unit"] == 1.0
    assert (moved / "textures" / "wall_albedo.png").is_file()
    wall = next(item for item in reloaded["instances"] if item["id"].endswith("Wall"))
    assert wall["world_transform"][3][1] == pytest.approx(2.0)
    scene = adapt(moved, tmp_path / "mitsuba", manifest=manifest)
    assert all("." not in key for key in scene)
    mi.set_variant("scalar_spectral_polarized")
    loaded = mi.load_dict(scene)
    assert loaded is not None
    ply = next((tmp_path / "mitsuba" / "geometry").glob("*.ply"))
    mesh = mi.load_dict({"type": "ply", "filename": str(ply)})
    assert mesh.vertex_count() == 3
    assert mesh.face_count() == 1


def test_normal_map_is_raw_and_preview_scale_is_not_baked_into_the_png(tmp_path: Path):
    image = tmp_path / "normal.png"
    _png(image, (128, 128, 255))
    material = {"polarization_class": POLARIZATION_PLASTIC, "albedo": [1, 1, 1], "roughness": 0.4, "metallic": 0.0, "transmission": 0.0, "normal": "normal.png"}
    # The PNG lives beside the bundle root. The BSDF points at it and does not rewrite bytes.
    before = image.read_bytes()
    bsdf = bsdf_dict(material, tmp_path)
    assert bsdf["type"] == "normalmap"
    assert bsdf["normalmap"]["raw"] is True
    assert image.read_bytes() == before
    encoded = np.array([128, 128, 255]) / 255.0
    decoded = encoded * 2.0 - 1.0
    assert decoded[2] == pytest.approx(1.0)


def test_missing_texture_raises(tmp_path: Path):
    material = {"polarization_class": DEPOLARIZING, "albedo_texture": "missing.png", "albedo": [1, 1, 1], "roughness": 1.0, "metallic": 0.0, "transmission": 0.0}
    with pytest.raises(RuntimeError, match="missing_texture"):
        bsdf_dict(material, tmp_path)


def test_ply_round_trip_keeps_a_vertex_normal_and_uv(tmp_path: Path):
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.25, 0.75]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    path = tmp_path / "triangle.ply"
    write_triangle_ply(path, vertices, faces, uvs, normals)
    mesh = mi.load_dict({"type": "ply", "filename": str(path)})
    assert mesh.vertex_count() == 3
    assert mesh.has_vertex_texcoords()
    assert mesh.has_vertex_normals()


def test_same_basename_textures_and_composition_arcs_survive_a_move(tmp_path: Path):
    import os

    from pxr import Sdf, Usd, UsdGeom, UsdLux

    from sensor_sim.scene_gen.room_bundle import dependency_failures, rewrite_asset_paths

    wood = tmp_path / "materials" / "wood" / "basecolor.png"
    metal = tmp_path / "materials" / "metal" / "basecolor.png"
    wood.parent.mkdir(parents=True)
    metal.parent.mkdir(parents=True)
    _png(wood, (10, 20, 30))
    _png(metal, (200, 10, 10))
    chair = tmp_path / "props" / "chair.usdc"
    chair.parent.mkdir()
    chair_stage = Usd.Stage.CreateNew(str(chair))
    UsdGeom.Xform.Define(chair_stage, "/Chair")
    seat = tmp_path / "props" / "seat.usdc"
    seat_stage = Usd.Stage.CreateNew(str(seat))
    UsdGeom.Xform.Define(seat_stage, "/Seat")
    seat_stage.GetRootLayer().Save()
    chair_stage.GetRootLayer().subLayerPaths.append("./seat.usdc")
    chair_stage.GetRootLayer().Save()
    payload = tmp_path / "props" / "payload.usdc"
    payload_stage = Usd.Stage.CreateNew(str(payload))
    UsdGeom.Xform.Define(payload_stage, "/Payload")
    payload_stage.GetRootLayer().Save()
    usd_path = tmp_path / "bundle" / "scene.usdc"
    usd_path.parent.mkdir()
    stage = Usd.Stage.CreateNew(str(usd_path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    dome = UsdLux.DomeLight.Define(stage, "/World/env_light")
    hdr = tmp_path / "sky.hdr"
    hdr.write_bytes(b"sky-hdr")
    dome.CreateTextureFileAttr().Set(Sdf.AssetPath(str(hdr)))
    shader_tex = tmp_path / "wall.png"
    _png(shader_tex, (1, 2, 3))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Wall")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.GetPrim().CreateAttribute("wood", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(wood)))
    mesh.GetPrim().CreateAttribute("metal", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(metal)))
    mesh.GetPrim().CreateAttribute("shader_file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(shader_tex)))
    stage.GetRootLayer().Save()
    stage.GetPrimAtPath("/World").GetReferences().AddReference(str(chair))
    stage.GetPrimAtPath("/World").GetPayloads().AddPayload(str(payload))
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(usd_path))
    report = rewrite_asset_paths(reopened, usd_path, usd_path.parent / "textures", [tmp_path])
    reopened.GetRootLayer().Save()
    assert dependency_failures(report) == []
    names = sorted(path.name for path in (usd_path.parent / "textures").iterdir())
    assert "wood_basecolor.png" in names
    assert "metal_basecolor.png" in names
    assert (usd_path.parent / "usd_dependencies").exists()
    moved = tmp_path / "moved_bundle"
    shutil.copytree(usd_path.parent, moved)
    previous = Path.cwd()
    os.chdir("/tmp")
    try:
        opened = Usd.Stage.Open(str(moved / "scene.usdc"))
    finally:
        os.chdir(previous)
    assert opened is not None
    wood_path = opened.GetPrimAtPath("/World/Wall").GetAttribute("wood").Get().path
    metal_path = opened.GetPrimAtPath("/World/Wall").GetAttribute("metal").Get().path
    assert wood_path != metal_path
    assert (moved / wood_path).is_file()
    assert (moved / metal_path).is_file()
    assert (moved / opened.GetPrimAtPath("/World/env_light").GetAttribute("inputs:texture:file").Get().path).is_file()
    resolved = opened.GetPrimAtPath("/World").GetPrimStack()
    asset_paths = []
    for spec in resolved:
        asset_paths.extend(item.assetPath for item in spec.referenceList.prependedItems)
        asset_paths.extend(item.assetPath for item in spec.payloadList.prependedItems)
    assert asset_paths
    assert all(not path.startswith("/") for path in asset_paths)
    assert all((moved / path).is_file() or (moved / "scene.usdc").parent.joinpath(path).is_file() for path in asset_paths)


def test_missing_required_texture_is_a_census_failure():
    from sensor_sim.scene_gen.export_census import CensusError, assert_census_passed, build_census

    payload = build_census([], {}, scene_id="fixture", missing_files=[{"path": "textures/missing.png", "reason": "missing_file"}])
    with pytest.raises(CensusError, match="missing_file"):
        assert_census_passed(payload)


def test_placeholder_is_not_a_failure_and_absent_mesh_is():
    from sensor_sim.scene_gen.export_census import CensusError, assert_census_passed, build_census

    objects = [
        {"name": "room.placeholder", "type": "MESH", "hide_render": False, "in_view_layer": True, "vertices": 8, "evaluated_vertices": 8, "polygons": 4, "materials": ["shell"], "collections": ["placeholders"], "modifiers": []},
        {"name": "hoof_parent_temp", "type": "MESH", "hide_render": False, "in_view_layer": True, "vertices": 1, "evaluated_vertices": 1, "polygons": 0, "materials": [], "collections": [], "modifiers": []},
        {"name": "Cabinet", "type": "MESH", "hide_render": False, "in_view_layer": True, "vertices": 12, "evaluated_vertices": 12, "polygons": 6, "materials": ["wood"], "collections": ["kitchen"], "modifiers": []},
    ]
    payload = build_census(objects, {}, scene_id="Kitchen_full_33")
    reasons = {row["name"]: row["reason"] for row in payload["objects"]}
    assert reasons["room.placeholder"] == "deleted_placeholder"
    assert reasons["hoof_parent_temp"] == "hoof_parent_temp"
    assert reasons["Cabinet"] == "not_in_stage"
    with pytest.raises(CensusError, match="not_in_stage"):
        assert_census_passed(payload)
    present = build_census(objects, {"cabinet": "/World/Cabinet"}, scene_id="Kitchen_full_33")
    assert present["successfully_matched_meshes"] == 1
    assert present["missing_expected_meshes"] == []
    assert_census_passed(present)


def test_stable_ids_collide_instead_of_being_reused():
    from sensor_sim.scene_gen.export_census import CensusError, assign_stable_ids

    objects = [
        {"name": "A", "stable_id": "same", "collections": []},
        {"name": "B", "stable_id": "same", "collections": []},
    ]
    with pytest.raises(CensusError, match="stable_id_collision"):
        assign_stable_ids(objects, "scene")


def test_nested_xform_negative_scale_and_point_instancer(tmp_path: Path):
    from pxr import Gf, Sdf, Usd, UsdGeom

    from sensor_sim.scene_gen.usd_to_mitsuba import _flip_if_mirrored, read_stage_geometry, validate_mesh_arrays

    stage = Usd.Stage.CreateNew(str(tmp_path / "instances.usdc"))
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
    parent = UsdGeom.Xform.Define(stage, "/World/Parent")
    parent.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 0.0))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Parent/Child")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.AddTranslateOp().Set(Gf.Vec3d(3.0, 0.0, 0.0))
    mesh.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))
    prototype = UsdGeom.Mesh.Define(stage, "/World/Proto")
    prototype.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 0, 1)])
    prototype.CreateFaceVertexCountsAttr([3])
    prototype.CreateFaceVertexIndicesAttr([0, 1, 2])
    instancer = UsdGeom.PointInstancer.Define(stage, "/World/Instances")
    instancer.CreatePrototypesRel().SetTargets([prototype.GetPath()])
    instancer.CreateProtoIndicesAttr([0, 0])
    instancer.CreatePositionsAttr([(0, 0, 0), (5, 0, 0)])
    stage.GetRootLayer().Save()
    opened = Usd.Stage.Open(str(tmp_path / "instances.usdc"))
    geometry = read_stage_geometry(opened, tmp_path)
    child = next(item for item in geometry["instances"] if item["usd_path"].endswith("Child"))
    assert child["world_transform"][3][0] == pytest.approx(6.0)
    prototype_row = next(item for item in geometry["prototypes"] if item["source_object"] == "Child")
    flipped, _ = _flip_if_mirrored(prototype_row["points"], prototype_row["faces"], prototype_row["normals"], prototype_row["prototype_local_transform"])
    assert flipped.tolist() != prototype_row["faces"].tolist()
    instancer_row = next(item for item in geometry["instances"] if item["kind"] == "point_instancer")
    assert instancer_row["prototype_transform_included"] is True
    assert len(instancer_row["proto_indices"]) == 2
    # /World is translated by 1 and the second instance sits at x=5 in instancer space.
    assert instancer_row["matrices"][1][3][0] == pytest.approx(6.0)
    face_varying = UsdGeom.Mesh.Define(stage, "/World/FaceVarying")
    face_varying.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    face_varying.CreateFaceVertexCountsAttr([3])
    face_varying.CreateFaceVertexIndicesAttr([0, 1, 2])
    primvar = UsdGeom.PrimvarsAPI(face_varying.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    primvar.Set([(0, 0), (1, 0), (0, 1)])
    stage.GetRootLayer().Save()
    again = read_stage_geometry(Usd.Stage.Open(str(tmp_path / "instances.usdc")), tmp_path)
    varying = next(item for item in again["prototypes"] if item["source_object"] == "FaceVarying")
    assert varying["uv_primvar"]["interpolation"] == "faceVarying"
    assert len(varying["uvs"]) == len(varying["points"])
    missing_normals = next(item for item in again["prototypes"] if item["source_object"] == "Proto")
    assert np.linalg.norm(missing_normals["normals"], axis=1).min() > 0
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 1, 0]])
    normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (4, 1))
    uvs = np.zeros((4, 2))
    warnings = validate_mesh_arrays(points, faces, normals, uvs, textured=False, prototype_id="mixed")
    assert warnings[0]["warning"] == "degenerate_triangle"
    with pytest.raises(RuntimeError, match="degenerate_triangle"):
        validate_mesh_arrays(points[:3], np.array([[0, 1, 0]]), normals[:3], uvs[:3], textured=False, prototype_id="flat")


def test_vertical_sensor_fit_does_not_use_the_horizontal_formula():
    from sensor_sim.scene_gen.usd_to_mitsuba import camera_report

    horizontal = camera_report({"lens_mm": 15.0, "sensor_width_mm": 32.0, "sensor_height_mm": 18.0, "sensor_fit": "HORIZONTAL", "resolution": [1280, 720], "origin_m": [0, 0, 0], "forward": [0, 1, 0]})
    vertical = camera_report({"lens_mm": 15.0, "sensor_width_mm": 32.0, "sensor_height_mm": 18.0, "sensor_fit": "VERTICAL", "resolution": [1280, 720], "origin_m": [0, 0, 0], "forward": [0, 1, 0]})
    assert horizontal["fov_axis"] == "x"
    assert vertical["fov_axis"] == "y"
    assert vertical["fov"] < horizontal["fov"]


def test_dielectric_approximation_is_a_warning_and_gray_fallback_fails():
    from sensor_sim.scene_gen.usd_to_mitsuba import UsdMitsubaError, annotate_material, material_conversion_failures

    dielectric = annotate_material({"id": "glass", "polarization_class": "polarization_aware_dielectric", "fallback_reason": ""})
    assert dielectric["ior_source"] == "fallback_1.5"
    assert dielectric["spectral_source"] == "rgb_albedo_approximation"
    assert any(item["warning"] == "clearcoat_unavailable" for item in dielectric["warnings"])
    assert material_conversion_failures([dielectric]) == []
    assert material_conversion_failures([{"id": "wall", "fallback_reason": "no_bound_material"}])[0]["reason"] == "no_bound_material"
    assert UsdMitsubaError is not None


def test_one_pixel_dielectric_stokes_keeps_channel_order(tmp_path: Path):
    """Channel order on the smallest film this Mitsuba build can render.

    A 1×1 film raises ``jit_var_loop_end`` inside Mitsuba 3.9.1. A 2×2 film is
    the stand-in that still checks the dielectric Stokes channel order.
    """
    import mitsuba as mi

    from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, stokes_scene
    from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES

    mi.set_variant("scalar_spectral_polarized")
    report = render_stokes(stokes_scene((2, 2)), tmp_path / "stokes.exr", spp=1, seed=1)
    assert report["channel_names"] == list(CHANNEL_NAMES)
    assert report["shape"][0] == 2 and report["shape"][1] == 2
    assert report["nonfinite_pixel_count"] == 0
