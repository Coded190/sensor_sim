"""Stage lights and subset splits for the Mitsuba adapter. No kitchen blend is opened."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.scene_gen.room_bundle import manifest_from_stage
from sensor_sim.scene_gen.usd_to_mitsuba import (
    BLENDER_ENVIRONMENT_TO_MITSUBA,
    UsdMitsubaError,
    adapt,
    bsdf_dict,
    lights_from_stage,
    material_record_from_prim,
    read_stage_geometry,
    usd_matrix_to_mitsuba,
)


def _camera() -> dict:
    return {
        "id": "camera_0_0",
        "origin_m": [0.0, -2.0, 1.0],
        "forward": [0.0, 1.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "lens_mm": 15.0,
        "sensor_width_mm": 32.0,
        "sensor_height_mm": 18.0,
        "sensor_fit": "HORIZONTAL",
        "resolution": [8, 8],
    }


def _write_latlong(path: Path) -> None:
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    image = np.ones((4, 8, 3), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(image).write(str(path))


def _window_matrix():
    from pxr import Gf

    # Row-vector USD matrix. Local Z is (0, -1, 0), so the light emits along +Y.
    return Gf.Matrix4d(
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        13.0, 0.636, 1.513, 1.0,
    )


def test_window_rect_faces_positive_y_and_a_portal_is_excluded(tmp_path: Path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    bundle = tmp_path / "bundle"
    _write_latlong(bundle / "textures" / "world.exr")
    stage = Usd.Stage.CreateNew(str(bundle / "scene.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Wall")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    rect = UsdLux.RectLight.Define(stage, "/World/Area")
    rect.CreateWidthAttr(1.0)
    rect.CreateHeightAttr(1.0)
    UsdLux.LightAPI(rect).CreateIntensityAttr(10.0 / math.pi)
    UsdGeom.Xformable(rect.GetPrim()).AddTransformOp().Set(_window_matrix())
    portal = UsdLux.RectLight.Define(stage, "/World/Portal")
    portal.CreateWidthAttr(1.0)
    portal.CreateHeightAttr(1.0)
    UsdLux.LightAPI(portal).CreateIntensityAttr(10.0 / math.pi)
    UsdGeom.Xformable(portal.GetPrim()).AddTransformOp().Set(_window_matrix())
    portal.GetPrim().CreateAttribute("sensor_sim:cycles_portal", Sdf.ValueTypeNames.Bool).Set(True)
    sphere = UsdLux.SphereLight.Define(stage, "/World/Point")
    sphere.CreateRadiusAttr(0.0)
    UsdLux.LightAPI(sphere).CreateIntensityAttr(4.0)
    UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    dome = UsdLux.DomeLight.Define(stage, "/World/env_light")
    dome.CreateTextureFileAttr().Set(Sdf.AssetPath("textures/world.exr"))
    UsdLux.LightAPI(dome).CreateIntensityAttr(1.0)
    UsdGeom.Xformable(dome.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, 90.0))
    stage.GetRootLayer().Save()

    opened = Usd.Stage.Open(str(bundle / "scene.usdc"))
    lights, environment = lights_from_stage(opened, bundle)
    area = next(light for light in lights if light["id"] == "Area")
    mitsuba = np.asarray(usd_matrix_to_mitsuba(area["matrix"]))
    np.testing.assert_allclose(mitsuba[:3, 3], [13.0, 0.636, 1.513], atol=1e-6)
    np.testing.assert_allclose(mitsuba[:3, 2], [0.0, 1.0, 0.0], atol=1e-6)
    assert area["included"] is True
    assert area["power_w"] == pytest.approx(10.0)
    portal_light = next(light for light in lights if light["id"] == "Portal")
    assert portal_light["included"] is False
    assert portal_light["power_w"] == pytest.approx(10.0)
    point = next(light for light in lights if light["id"] == "Point")
    assert point["type"] == "point"
    assert point["intensity"] == pytest.approx(1.0)
    assert point["position"] == pytest.approx([1.0, 2.0, 3.0])
    assert environment["filename"] == "textures/world.exr"
    assert environment["scale"] == pytest.approx(1.0)
    assert environment["usd_euler_deg"] == pytest.approx([90.0, 0.0, 90.0])
    assert environment["mitsuba_to_world"] == BLENDER_ENVIRONMENT_TO_MITSUBA

    manifest = manifest_from_stage(bundle, {"scene": {"name": "fixture"}, "cameras": [_camera()]})
    unbound = {item["id"] for item in manifest["materials"] if item.get("fallback_reason")}
    scene = adapt(bundle, tmp_path / "mitsuba", manifest=manifest, variant="scalar_spectral_polarized", recorded_unbound=unbound)
    assert "Portal" not in scene
    assert "Area" in scene
    assert scene["environment"]["scale"] == pytest.approx(1.0)
    import mitsuba as mi

    mi.set_variant("scalar_spectral_polarized")
    assert mi.load_dict(scene) is not None


def test_gray_dome_is_rejected(tmp_path: Path):
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    bundle = tmp_path / "bundle"
    gray = bundle / "textures" / "color_204204204.hdr"
    gray.parent.mkdir(parents=True)
    gray.write_bytes(b"gray")
    stage = Usd.Stage.CreateNew(str(bundle / "scene.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    dome = UsdLux.DomeLight.Define(stage, "/World/env_light")
    dome.CreateTextureFileAttr().Set(Sdf.AssetPath("textures/color_204204204.hdr"))
    stage.GetRootLayer().Save()
    with pytest.raises(UsdMitsubaError, match="gray_dome"):
        lights_from_stage(Usd.Stage.Open(str(bundle / "scene.usdc")), bundle)


def test_transmission_attribute_selects_dielectric_with_authored_ior(tmp_path: Path):
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateNew(str(tmp_path / "glass.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    material = UsdShade.Material.Define(stage, "/World/Materials/Glass")
    shader = UsdShade.Shader.Define(stage, "/World/Materials/Glass/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.02)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.45)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.2)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    material.GetPrim().CreateAttribute("sensor_sim:transmission_weight", Sdf.ValueTypeNames.Float).Set(0.8)
    stage.GetRootLayer().Save()
    opened = Usd.Stage.Open(str(tmp_path / "glass.usdc"))
    record = material_record_from_prim(opened.GetPrimAtPath("/World/Materials/Glass"), tmp_path)
    assert record["polarization_class"] == "polarization_aware_dielectric"
    assert record["ior"] == pytest.approx(1.45)
    assert record["ior_source"] == "authored"
    bsdf = bsdf_dict(record, tmp_path)
    assert bsdf["type"] == "dielectric"
    assert bsdf["int_ior"] == pytest.approx(1.45)


def test_named_glass_opacity_selects_dielectric_without_using_opacity_as_transmittance(tmp_path: Path):
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateNew(str(tmp_path / "named.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    material = _preview(stage, "/World/Materials/shader_glass_007", roughness=0.02)
    shader = UsdShade.Shader(material.GetPrim().GetChild("Preview"))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.2)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    material.GetPrim().CreateAttribute("sensor_sim:source_material", Sdf.ValueTypeNames.String).Set("shader_glass.014")
    material.GetPrim().CreateAttribute("sensor_sim:transmission_weight", Sdf.ValueTypeNames.Float).Set(0.0)
    stage.GetRootLayer().Save()
    opened = Usd.Stage.Open(str(tmp_path / "named.usdc"))
    record = material_record_from_prim(opened.GetPrimAtPath("/World/Materials/shader_glass_007"), tmp_path)
    assert record["transmission_source"] == "glass_opacity_approximation"
    assert record["opacity_note"] == "opacity_is_not_transmittance"
    assert record["ior"] == pytest.approx(1.5)
    assert bsdf_dict(record, tmp_path)["int_ior"] == pytest.approx(1.5)


def test_two_material_bind_subsets_become_two_prototypes(tmp_path: Path):
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    stage = Usd.Stage.CreateNew(str(bundle / "scene.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Oven")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    bone = _preview(stage, "/World/Materials/Bone", roughness=0.4)
    glass = _preview(stage, "/World/Materials/Glass", roughness=0.02)
    glass.GetPrim().CreateAttribute("sensor_sim:transmission_weight", Sdf.ValueTypeNames.Float).Set(0.9)
    shader = UsdShade.Shader(glass.GetPrim().GetChild("Preview"))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    UsdGeom.Subset.CreateGeomSubset(mesh, "bone", UsdGeom.Tokens.face, Vt.IntArray([0]), "materialBind")
    UsdGeom.Subset.CreateGeomSubset(mesh, "glass", UsdGeom.Tokens.face, Vt.IntArray([1]), "materialBind")
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/Oven/bone")).Bind(bone)
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/Oven/glass")).Bind(glass)
    stage.GetRootLayer().Save()

    geometry = read_stage_geometry(Usd.Stage.Open(str(bundle / "scene.usdc")), bundle)
    oven = [item for item in geometry["prototypes"] if item["source_object"] == "Oven"]
    assert len(oven) == 2
    assert {item["face_count"] for item in oven} == {1}
    manifest = manifest_from_stage(bundle, {"scene": {"name": "fixture"}, "cameras": [_camera()]})
    materials = {item["material_id"] for item in manifest["geometry_prototypes"] if "Oven" in item["id"]}
    assert len(materials) == 2
    glass_row = next(item for item in manifest["materials"] if item["id"].endswith("Glass"))
    assert glass_row["polarization_class"] == "polarization_aware_dielectric"
    assert glass_row["ior"] == pytest.approx(1.33)


def _preview(stage, path: str, roughness: float):
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.5, 0.5, 0.5))
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material
