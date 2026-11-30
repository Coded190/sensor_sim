"""Summarize named meshes on a stage after a USD reference is composed.

The Kitchen check uses this on the Kit stage after spawn_from_usd. The same
function runs on the source USDC so the world bounds can be compared.
"""

from __future__ import annotations

from pxr import Usd, UsdGeom, UsdShade

OVEN_NAME = "OvenFactory_2633656__spawn_asset_6227629_"
LOUVER_NAME = "LouverDoorFactory_3464363__spawn_asset_4_"
TARGETS = {"oven": OVEN_NAME, "louver": LOUVER_NAME}


def _bounds(prim) -> dict:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum = box.GetMin()
    maximum = box.GetMax()
    return {
        "world_min": [float(minimum[0]), float(minimum[1]), float(minimum[2])],
        "world_max": [float(maximum[0]), float(maximum[1]), float(maximum[2])],
    }


def _shader_id(material) -> str:
    if not material:
        return ""
    for child in material.GetPrim().GetChildren():
        shader = UsdShade.Shader(child)
        if shader and shader.GetIdAttr().Get():
            return str(shader.GetIdAttr().Get())
    return ""


def describe_mesh(prim) -> dict:
    mesh = UsdGeom.Mesh(prim)
    binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
    material = binding.GetMaterial() if binding else None
    subsets = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        subset_prim = subset.GetPrim()
        subset_binding = UsdShade.MaterialBindingAPI(subset_prim).GetDirectBinding()
        subset_material = subset_binding.GetMaterial() if subset_binding else None
        subsets.append(
            {
                "name": subset_prim.GetName(),
                "family": str(subset.GetFamilyNameAttr().Get() or ""),
                "material": "" if not subset_material else str(subset_material.GetPath()),
                "shader_id": _shader_id(subset_material),
                "faces": len(subset.GetIndicesAttr().Get() or []),
            }
        )
    return {
        "path": str(prim.GetPath()),
        "name": prim.GetName(),
        "active": prim.IsActive(),
        "purpose": str(mesh.GetPurposeAttr().Get() or "default"),
        "visibility": str(UsdGeom.Imageable(prim).ComputeVisibility(Usd.TimeCode.Default())),
        "mesh_material": "" if not material else str(material.GetPath()),
        "mesh_shader_id": _shader_id(material),
        "subsets": subsets,
        **_bounds(prim),
    }


def summarize(stage, root: str) -> dict:
    root_prim = stage.GetPrimAtPath(root)
    meshes = []
    if root_prim.IsValid():
        for prim in Usd.PrimRange(root_prim):
            if prim.GetTypeName() == "Mesh":
                meshes.append(prim)
    found = {}
    for label, name in TARGETS.items():
        matches = [prim for prim in meshes if prim.GetName() == name]
        found[label] = None if not matches else describe_mesh(matches[0])
        if len(matches) > 1:
            found[label]["duplicate_count"] = len(matches)
    return {
        "root": root,
        "root_valid": root_prim.IsValid(),
        "mesh_count": len(meshes),
        "targets": found,
    }


def bounds_match(left: dict | None, right: dict | None, tolerance: float = 1e-3) -> bool:
    if not left or not right:
        return False
    for key in ("world_min", "world_max"):
        if any(abs(a - b) > tolerance for a, b in zip(left[key], right[key])):
            return False
    return True


def same_binding_pattern(left: dict | None, right: dict | None) -> bool:
    if not left or not right:
        return False
    if not left["subsets"] or not right["subsets"]:
        return False
    for record in (left, right):
        if record["mesh_shader_id"] != "UsdPreviewSurface":
            return False
        for subset in record["subsets"]:
            if subset["family"] != "materialBind" or subset["shader_id"] != "UsdPreviewSurface":
                return False
    return True


def conclusion(file_summary: dict, composed_summary: dict) -> str:
    file_oven = file_summary["targets"]["oven"]
    composed_oven = composed_summary["targets"]["oven"]
    composed_louver = composed_summary["targets"]["louver"]
    if composed_oven is None:
        return "composition_dropped_oven"
    if composed_louver is None:
        return "composition_dropped_louver"
    if not bounds_match(file_oven, composed_oven):
        return "composed_bounds_differ"
    if same_binding_pattern(composed_oven, composed_louver):
        return "rtx_not_drawing"
    return "binding_pattern_differs"
