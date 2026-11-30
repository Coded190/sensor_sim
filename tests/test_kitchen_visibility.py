"""Kitchen composed-stage and Principled-constant restore checks. No room blend is opened."""

from __future__ import annotations

from pathlib import Path

import pytest

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from sensor_sim.scene_gen.composed_stage import conclusion, summarize
from sensor_sim.scene_gen.preview_surface import (
    apply_official_glass,
    blender_usd_intensity,
    restore_authored_opacity,
    restore_point_intensities,
    retarget_dome,
    use_baked_world,
)
from sensor_sim.scene_gen.restore_principled import apply_record, assignments, material_prefix


def _preview(stage, path: str, opacity: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Principled_BSDF")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.03)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mesh(stage, path: str, material: UsdShade.Material, origin: Gf.Vec3f) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([origin, origin + Gf.Vec3f(1, 0, 0), origin + Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateExtentAttr([origin, origin + Gf.Vec3f(1, 1, 0)])
    subset = UsdGeom.Subset.CreateGeomSubset(mesh, material.GetPrim().GetName(), UsdGeom.Tokens.face, [0], familyName="materialBind")
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _stage(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "scene.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    oven_material = _preview(stage, "/World/_materials/shader_grained_metal_007", 1.0)
    louver_material = _preview(stage, "/World/_materials/shader_galvanized_metal_004", 1.0)
    _mesh(stage, "/World/OvenFactory_2633656__spawn_asset_6227629_/OvenFactory_2633656__spawn_asset_6227629_", oven_material, Gf.Vec3f(13.7, 8.6, 0.14))
    _mesh(stage, "/World/LouverDoorFactory_3464363__spawn_asset_4_/LouverDoorFactory_3464363__spawn_asset_4_", louver_material, Gf.Vec3f(14.0, 6.0, 0.14))
    stage.GetRootLayer().Save()
    return path


def test_composed_reference_keeps_oven_and_louver(tmp_path: Path):
    source = _stage(tmp_path / "file")
    file_stage = Usd.Stage.Open(str(source))
    composed = Usd.Stage.CreateInMemory()
    room = UsdGeom.Xform.Define(composed, "/World/Room")
    room.GetPrim().GetReferences().AddReference(str(source))
    file_summary = summarize(file_stage, "/World")
    composed_summary = summarize(composed, "/World/Room")
    assert file_summary["mesh_count"] == 2
    assert composed_summary["mesh_count"] == 2
    assert composed_summary["targets"]["oven"]["active"] is True
    assert composed_summary["targets"]["louver"]["subsets"][0]["family"] == "materialBind"
    assert conclusion(file_summary, composed_summary) == "rtx_not_drawing"


def test_missing_oven_is_a_composition_drop(tmp_path: Path):
    source = _stage(tmp_path / "file")
    file_stage = Usd.Stage.Open(str(source))
    file_stage.GetPrimAtPath("/World/OvenFactory_2633656__spawn_asset_6227629_").SetActive(False)
    file_stage.GetRootLayer().Save()
    composed = Usd.Stage.CreateInMemory()
    room = UsdGeom.Xform.Define(composed, "/World/Room")
    room.GetPrim().GetReferences().AddReference(str(source))
    verdict = conclusion(summarize(file_stage, "/World"), summarize(composed, "/World/Room"))
    assert verdict == "composition_dropped_oven"


def test_restore_writes_constants_and_leaves_opacity(tmp_path: Path):
    path = _stage(tmp_path / "file")
    stage = Usd.Stage.Open(str(path))
    material = UsdShade.Material(stage.GetPrimAtPath("/World/_materials/shader_grained_metal_007"))
    record = {
        "shader": "principled",
        "metallic": {"present": True, "linked": False, "default": 1.0},
        "coat_weight": {"present": True, "linked": False, "default": 0.4},
        "coat_roughness": {"present": True, "linked": False, "default": 0.1},
        "ior": {"present": True, "linked": False, "default": 1.45},
        "sheen_weight": {"present": True, "linked": False, "default": 0.2},
        "transmission_weight": {"present": True, "linked": True, "default": 0.8},
    }
    result = apply_record(material, record, "shader_grained_metal.003")
    shader = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_grained_metal_007/Principled_BSDF"))
    assert result["status"] == "written"
    assert shader.GetInput("metallic").Get() == pytest.approx(1.0)
    assert shader.GetInput("clearcoat").Get() == pytest.approx(0.4)
    assert shader.GetInput("opacity").Get() == pytest.approx(1.0)
    assert material.GetPrim().GetAttribute("sensor_sim:sheen_weight").Get() == pytest.approx(0.2)
    assert not material.GetPrim().GetAttribute("sensor_sim:transmission_weight")
    glass = _preview(stage, "/World/_materials/shader_glass_007", 0.0)
    glass_record = dict(record)
    glass_record["metallic"] = {"present": True, "linked": False, "default": 0.0}
    glass_record["transmission_weight"] = {"present": True, "linked": False, "default": 1.0}
    apply_record(glass, glass_record, "shader_glass.014")
    assert UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_glass_007/Principled_BSDF")).GetInput("opacity").Get() == 0.0


def test_slot_order_maps_blend_names_and_rejects_a_mismatch(tmp_path: Path):
    path = _stage(tmp_path / "file")
    stage = Usd.Stage.Open(str(path))
    assert material_prefix("shader_grained_metal.003") == material_prefix("shader_grained_metal_007")
    census = [
        {
            "usd_path": "/World/OvenFactory_2633656__spawn_asset_6227629_/OvenFactory_2633656__spawn_asset_6227629_",
            "materials": ["shader_grained_metal.003"],
        },
        {
            "usd_path": "/World/LouverDoorFactory_3464363__spawn_asset_4_/LouverDoorFactory_3464363__spawn_asset_4_",
            "materials": ["shader_wood.001"],
        },
    ]
    records = {"shader_grained_metal.003": {"shader": "principled", "surface": "ShaderNodeBsdfPrincipled", "metallic": {"present": True, "linked": False, "default": 0.75}}}
    rows = assignments(census, stage, records)
    assert rows[0]["status"] == "written"
    assert rows[0]["written"]["metallic"] == 0.75
    assert rows[1]["status"] == "slot_name_mismatch"


def test_official_glass_opacity_and_dome_texture(tmp_path: Path):
    from pxr import UsdLux

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    _preview(stage, "/World/_materials/shader_glass_007", 0.0)
    _preview(stage, "/World/_materials/shader_bone_006", 0.0)
    UsdLux.DomeLight.Define(stage, "/World/env_light").CreateTextureFileAttr().Set("./textures/color_204204204.hdr")
    assert apply_official_glass(stage) == 1
    glass = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_glass_007/Principled_BSDF"))
    bone = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_bone_006/Principled_BSDF"))
    assert glass.GetInput("opacity").Get() == pytest.approx(0.2)
    assert glass.GetInput("opacityThreshold").Get() == pytest.approx(0.0)
    assert glass.GetInput("opacityMode").Get() == "transparent"
    assert glass.GetInput("metallic").Get() == pytest.approx(0.0)
    assert bone.GetInput("opacity").Get() == pytest.approx(0.0)
    assert retarget_dome(stage, "textures/world.hdr") == "textures/world.hdr"
    _preview(stage, "/World/_materials/shader_lamp_bulb_nonemissive_001", 0.0)
    _preview(stage, "/World/_materials/shader_bone_005", 0.0)
    assert apply_official_glass(stage) == 1
    bulb = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_lamp_bulb_nonemissive_001/Principled_BSDF"))
    assert bulb.GetInput("opacity").Get() == pytest.approx(0.2)
    assert restore_authored_opacity(stage, {"shader_bone_005": 1.0}) == 1
    bone = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_bone_005/Principled_BSDF"))
    assert bone.GetInput("opacity").Get() == pytest.approx(1.0)
    sphere = UsdLux.SphereLight.Define(stage, "/World/PointLampFactory_1__spawn_asset_2_")
    sphere.CreateIntensityAttr(1.0e8)
    written = restore_point_intensities(stage, {"PointLampFactory(1).spawn_asset(2)": 68.78})
    assert written["PointLampFactory_1__spawn_asset_2_"] == pytest.approx(blender_usd_intensity(68.78))
    assert use_baked_world(stage)["intensity"] == pytest.approx(1.0)
