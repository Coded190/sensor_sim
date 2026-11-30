"""Hop decisions for the Kitchen drop trace. No room blend or USD is opened."""

from sensor_sim.scene_gen.oven_drop_trace import (
    bake_hop,
    blend_hop,
    camera_hop,
    export_deletion_hop,
    first_absent,
    group_for,
    rtx_hop,
    spawn_hop,
    usdc_hop,
)


def test_oven_hops_stay_present_until_pixels_fail():
    row = {"type": "MESH", "name": "OvenFactory(2633656).spawn_asset(6227629)", "vertices": 19926, "materials": ["shader_metal.016"], "reason": "", "in_view_layer": True}
    hops = {
        "blend": blend_hop(row),
        "export_deletion": export_deletion_hop(row),
        "bake": bake_hop(row),
        "usdc": usdc_hop({"active": True, "purpose": "default", "subset_count": 4, "double_sided": True}),
        "spawn": spawn_hop({"world_min": [0, 0, 0], "world_max": [1, 1, 1]}, {"world_min": [0, 0, 0], "world_max": [1, 1, 1.0001], "path": "/World/Room/Oven"}),
        "camera": camera_hop(12000, 0.1, ""),
        "rtx_pixels": rtx_hop(80.0, 10.0, 12000),
    }
    assert first_absent(hops) == "rtx_pixels"
    assert group_for("rtx_pixels", row) == "rtx_pixels"


def test_repairs_remove_subsets_or_rewrite_normals(tmp_path):
    from pxr import Usd, UsdGeom
    from sensor_sim.scene_gen.mesh_draw_repair import drop_geom_subsets, replace_with_vertex_normals

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/OvenFactory_2633656__spawn_asset_6227629_")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateNormalsAttr([(0, 0, 1), (0, 0, 1), (0, 0, 1)])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.Subset.CreateGeomSubset(mesh, "metal", UsdGeom.Tokens.face, [0])
    names = {"OvenFactory_2633656__spawn_asset_6227629_"}
    assert drop_geom_subsets(stage, names) == 1
    assert UsdGeom.Subset.GetAllGeomSubsets(mesh) == []
    assert replace_with_vertex_normals(stage, names) == 1
    assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex


def test_glass_subset_becomes_its_own_mesh(tmp_path):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdShade
    from sensor_sim.scene_gen.mesh_draw_repair import detach_subset_as_mesh, restore_material_subsets

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Oven")
    for name in ("shader_metal_012", "shader_glass_007"):
        material = UsdShade.Material.Define(stage, f"/World/_materials/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/_materials/{name}/Principled_BSDF")
        shader.CreateIdAttr("UsdPreviewSurface")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Oven/OvenFactory_2633656__spawn_asset_6227629_")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 3, 2])
    mesh.CreateNormalsAttr([(0, 0, 1)] * 6)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateDoubleSidedAttr(True)
    slots = np.array([0, 1], dtype=np.int32)
    counts = restore_material_subsets(stage, mesh.GetPrim().GetName(), ("shader_metal_012", "shader_glass_007"), slots)
    assert counts == {"shader_metal_012": 1, "shader_glass_007": 1}
    path = detach_subset_as_mesh(stage, mesh.GetPrim().GetName(), "shader_glass_007")
    body = UsdGeom.Subset.GetAllGeomSubsets(mesh)
    assert [subset.GetPrim().GetName() for subset in body] == ["shader_metal_012"]
    assert list(body[0].GetIndicesAttr().Get()) == [0]
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3]
    glass = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    assert list(glass.GetFaceVertexCountsAttr().Get()) == [3]
    bound = UsdShade.MaterialBindingAPI(glass.GetPrim()).GetDirectBinding().GetMaterial()
    assert bound.GetPrim().GetName() == "shader_glass_007"
    assert UsdGeom.Subset.GetAllGeomSubsets(glass) == []


def test_placeholder_is_export_deletion_and_louver_pixels_can_pass():
    placeholder = {"type": "MESH", "name": "OvenFactory(2633656).bbox_placeholder(6227629)", "vertices": 8, "materials": [], "reason": "deleted_placeholder", "in_view_layer": True}
    assert export_deletion_hop(placeholder)["state"] == "absent"
    assert group_for("blend", placeholder) == "export_deletion"
    assert rtx_hop(12.0, 40.0, 8000)["state"] == "present"
    assert camera_hop(1500, 0.0)["reason"] == "below_2000_pixels"
    assert spawn_hop({"world_min": [0, 0, 0], "world_max": [1, 1, 1]}, None)["reason"] == "not_in_composed_stage"
    assert usdc_hop(None)["reason"] == "prim_missing"
    assert bake_hop({"reason": "no_vertices_after_eval", "in_view_layer": True})["state"] == "absent"
