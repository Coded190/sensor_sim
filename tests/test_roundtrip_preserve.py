"""Emission, MaterialX rejection, and raw-export light census. No room blend is opened."""

from __future__ import annotations

from pathlib import Path

import pytest

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

import numpy as np

from sensor_sim.scene_gen.preview_surface import (
    composed_world_matrix,
    materialx_surface_paths,
    mark_cycle_portals,
    place_rect_lights,
    preserved_export_problems,
    rect_matrices_from_view,
    protect_parent_meshes,
    stale_hidden_origin,
    zero_opacity_subsets,
)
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


def test_opacity_zero_subset_does_not_remain_on_the_parent_mesh():
    stage = Usd.Stage.CreateInMemory()
    bone = _material(stage, "/World/_materials/shader_bone_005")
    bone.GetPrim().GetChild("Principled_BSDF").GetAttribute("inputs:opacity").Set(0.0)
    glass = _material(stage, "/World/_materials/shader_glass_007")
    glass.GetPrim().GetChild("Principled_BSDF").GetAttribute("inputs:opacity").Set(0.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Trinket")
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0), Gf.Vec3f(1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 3, 2])
    bone_subset = UsdGeom.Subset.CreateGeomSubset(mesh, "shader_bone_005", UsdGeom.Tokens.face, Vt.IntArray([1]), "materialBind")
    glass_subset = UsdGeom.Subset.CreateGeomSubset(mesh, "shader_glass_007", UsdGeom.Tokens.face, Vt.IntArray([0]), "materialBind")
    for subset, material in ((bone_subset, bone), (glass_subset, glass)):
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
        UsdShade.MaterialBindingAPI(subset.GetPrim()).Bind(material)
    assert len(zero_opacity_subsets(stage)) == 2
    result = protect_parent_meshes(stage)
    assert result["raised_to_one"] == 1
    assert result["opacity_zero_subsets_remaining"] == []
    assert result["split_meshes"] == ["/World/Trinket_glass"]
    assert float(bone.GetPrim().GetChild("Principled_BSDF").GetAttribute("inputs:opacity").Get()) == 1.0


def test_hidden_area_light_is_placed_on_the_parent_instead_of_the_origin():
    parent = np.eye(4)
    parent[:3, 3] = (13.0, 0.636, 1.513)
    composed = composed_world_matrix(parent, np.eye(4), np.eye(4))
    assert stale_hidden_origin((0.0, 0.0, 0.0), composed[:3, 3])
    np.testing.assert_allclose(composed[:3, 3], [13.0, 0.636, 1.513])
    stage = Usd.Stage.CreateInMemory()
    light = UsdLux.RectLight.Define(stage, "/World/Area_001")
    light.CreateWidthAttr(1.0)
    light.CreateHeightAttr(1.0)
    moved = place_rect_lights(stage, {"Area_001": composed})
    np.testing.assert_allclose(moved[0]["translation_m"], [13.0, 0.636, 1.513])
    matrices = rect_matrices_from_view(
        [
            {"name": "Area.001", "blender_type": "AREA", "composed_matrix": composed.tolist()},
            {"name": "Point", "blender_type": "POINT", "composed_matrix": np.eye(4).tolist()},
            {"name": "Area.002", "blender_type": "AREA"},
        ]
    )
    assert list(matrices) == ["Area_001"]


def test_preserved_export_rejects_the_gray_dome_and_an_area_light_at_the_origin():
    stage = Usd.Stage.CreateInMemory()
    UsdLux.DomeLight.Define(stage, "/World/env_light").CreateTextureFileAttr().Set("./textures/color_204204204.hdr")
    UsdLux.DomeLight(stage.GetPrimAtPath("/World/env_light")).CreateIntensityAttr(0.25)
    point = UsdLux.SphereLight.Define(stage, "/World/Point")
    point.CreateIntensityAttr(21.894)
    area = UsdLux.RectLight.Define(stage, "/World/Area")
    area.CreateIntensityAttr(3.183)
    view = {
        "lights": [
            {"name": "Point", "blender_type": "POINT", "energy_w": 21.894 * 3.141592653589793, "hide_render": False},
            {
                "name": "Area",
                "blender_type": "AREA",
                "hide_render": False,
                "is_portal": True,
                "composed_matrix": [[1, 0, 0, 13.0], [0, 1, 0, 0.6], [0, 0, 1, 1.5], [0, 0, 0, 1]],
            },
        ]
    }
    problems = preserved_export_problems(stage, view)
    assert any(item.startswith("dome_texture=") for item in problems)
    assert any(item.startswith("area_translation") for item in problems)
    assert any(item.startswith("portal_unmarked") for item in problems)
    place_rect_lights(stage, {"Area": view["lights"][1]["composed_matrix"]})
    mark_cycle_portals(stage, view["lights"])
    from sensor_sim.scene_gen.preview_surface import use_baked_world

    use_baked_world(stage, "textures/world.hdr")
    assert preserved_export_problems(stage, view) == []
