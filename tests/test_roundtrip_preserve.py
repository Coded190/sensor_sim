"""Emission, MaterialX rejection, and raw-export light census. No room blend is opened."""

from __future__ import annotations

from pathlib import Path

import pytest

from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

from sensor_sim.scene_gen.preview_surface import materialx_surface_paths
from sensor_sim.scene_gen.restore_principled import apply_record, emission_color
from sensor_sim.scene_gen.usd_export_summary import GENERAL_USD_CONVERSIONS, scene_map_document, summarize_usd_export


def _material(stage: Usd.Stage, path: str) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Principled_BSDF")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def test_emission_is_color_times_strength_and_skips_a_dark_or_linked_socket():
    dark = {"emission_strength": {"present": True, "linked": False, "default": 0.0}, "emission_color": {"present": True, "linked": False, "default": [1.0, 0.0, 0.0, 1.0]}}
    linked = {"emission_strength": {"present": True, "linked": True, "default": 4.0}, "emission_color": {"present": True, "linked": False, "default": [1.0, 0.0, 0.0, 1.0]}}
    lit = {"emission_strength": {"present": True, "linked": False, "default": 2.0}, "emission_color": {"present": True, "linked": False, "default": [0.5, 0.25, 0.0, 1.0]}}
    assert emission_color(dark) is None
    assert emission_color(linked) is None
    assert emission_color(lit) == pytest.approx((1.0, 0.5, 0.0))


def test_apply_record_writes_emissive_color_without_a_materialx_output(tmp_path: Path):
    stage = Usd.Stage.CreateInMemory()
    material = _material(stage, "/World/_materials/shader_lamp_001")
    result = apply_record(
        material,
        {
            "shader": "principled",
            "emission_strength": {"present": True, "linked": False, "default": 2.0},
            "emission_color": {"present": True, "linked": False, "default": [0.5, 0.25, 0.0, 1.0]},
            "sheen_weight": {"present": True, "linked": False, "default": 0.3},
            "transmission_weight": {"present": True, "linked": False, "default": 0.0},
        },
        "shader_lamp.001",
    )
    shader = UsdShade.Shader(stage.GetPrimAtPath("/World/_materials/shader_lamp_001/Principled_BSDF"))
    assert result["status"] == "written"
    assert list(shader.GetInput("emissiveColor").Get()) == pytest.approx([1.0, 0.5, 0.0])
    assert material.GetPrim().GetAttribute("sensor_sim:sheen_weight").Get() == pytest.approx(0.3)
    assert material.GetPrim().GetAttribute("sensor_sim:transmission_weight").Get() == pytest.approx(0.0)
    assert materialx_surface_paths(stage) == []
    stage.GetRootLayer().Export(str(tmp_path / "scene.usda"))
    assert "mtlx:surface" not in (tmp_path / "scene.usda").read_text(encoding="utf-8")


def test_summary_records_exploded_intensity_gray_dome_and_glass_opacity(tmp_path: Path):
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    sphere = UsdLux.SphereLight.Define(stage, "/World/PointLampFactory_1__spawn_asset_2_")
    sphere.CreateIntensityAttr(4.17e8)
    UsdGeom.Xformable(sphere).AddTranslateOp().Set((14.0, 7.0, 2.8))
    dome = UsdLux.DomeLight.Define(stage, "/World/env_light")
    dome.CreateIntensityAttr(0.25)
    dome.CreateTextureFileAttr().Set("./textures/color_204204204.hdr")
    _material(stage, "/World/_materials/shader_glass_007").GetPrim().GetChild("Principled_BSDF").GetAttribute("inputs:opacity").Set(0.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/OvenFactory_1__spawn_asset_2_")
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    placeholder = UsdGeom.Mesh.Define(stage, "/World/bbox_placeholder")
    placeholder.CreateFaceVertexCountsAttr([3])
    placeholder.CreateFaceVertexIndicesAttr([0, 1, 2])
    summary = summarize_usd_export(stage)
    assert summary["lights"][0]["intensity"] == pytest.approx(4.17e8)
    assert summary["lights"][0]["translation_m"] == pytest.approx([14.0, 7.0, 2.8])
    assert summary["lights"][1]["texture"].endswith("color_204204204.hdr")
    assert summary["lights"][1]["intensity"] == pytest.approx(0.25)
    assert summary["opacity_counts"]["0"] == 1
    assert summary["placeholder_meshes"] == ["/World/bbox_placeholder"]
    assert summary["oven_meshes"] == ["/World/OvenFactory_1__spawn_asset_2_"]
    assert summary["materialx_surfaces"] == []
    document = scene_map_document(stage, usd_path=str(tmp_path / "scene.usdc"))
    text = " ".join(GENERAL_USD_CONVERSIONS)
    assert "energy divided by pi" in text
    assert "Do not leave color_204204204.hdr" in text
    assert document["dome"]["texture"].endswith("color_204204204.hdr")
    assert document["consumers"]["UsdLux.DomeLight"]["isaac"].startswith("background")
