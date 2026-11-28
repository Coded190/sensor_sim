"""Write recorded Principled constants onto an exported UsdPreviewSurface.

Metallic, coat, and IOR use shader inputs that the Kitchen export already
authored. Sheen and transmission have no Preview Surface input, so they are
stored as custom attributes. Opacity is left as exported.
"""

from __future__ import annotations

import re

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

_SUFFIX = re.compile(r"[._]\d+$")
FLOAT_INPUTS = {
    "metallic": "metallic",
    "coat_weight": "clearcoat",
    "coat_roughness": "clearcoatRoughness",
    "ior": "ior",
}
CUSTOM = {
    "sheen_weight": "sensor_sim:sheen_weight",
    "transmission_weight": "sensor_sim:transmission_weight",
}


def material_prefix(name: str) -> str:
    stem = name
    while _SUFFIX.search(stem):
        stem = _SUFFIX.sub("", stem)
    return stem


def _preview_shader(material: UsdShade.Material) -> UsdShade.Shader | None:
    for child in material.GetPrim().GetChildren():
        shader = UsdShade.Shader(child)
        if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            return shader
    return None


def _constant(record: dict, key: str):
    value = record.get(key)
    if not isinstance(value, dict) or not value.get("present"):
        return None
    if value.get("linked"):
        return None
    default = value.get("default")
    if isinstance(default, (int, float)):
        return float(default)
    return None


def emission_color(record: dict) -> tuple[float, float, float] | None:
    """Preview Surface emissiveColor is Emission Color times Emission Strength.

    A linked socket is skipped. Strength at or below 0 is not a light source.
    This is the shader socket, not a Cycles EMIT shading pass.
    """
    strength = _constant(record, "emission_strength")
    color = record.get("emission_color")
    if strength is None or strength <= 0:
        return None
    if not isinstance(color, dict) or not color.get("present") or color.get("linked"):
        return None
    default = color.get("default")
    if not isinstance(default, list) or len(default) < 3:
        return None
    return tuple(float(default[index]) * float(strength) for index in range(3))


def apply_record(material: UsdShade.Material, record: dict, source_name: str) -> dict:
    shader = _preview_shader(material)
    if shader is None:
        return {"material": str(material.GetPath()), "source": source_name, "status": "no_preview_surface"}
    written = {}
    for source_key, input_name in FLOAT_INPUTS.items():
        value = _constant(record, source_key)
        if value is None:
            continue
        shader_input = shader.GetInput(input_name)
        if not shader_input:
            shader_input = shader.CreateInput(input_name, Sdf.ValueTypeNames.Float)
        shader_input.Set(value)
        written[input_name] = value
    emission = emission_color(record)
    if emission is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
        written["emissiveColor"] = [float(channel) for channel in emission]
    prim = material.GetPrim()
    for source_key, attribute_name in CUSTOM.items():
        value = _constant(record, source_key)
        if value is None:
            continue
        attribute = prim.GetAttribute(attribute_name)
        if not attribute:
            attribute = prim.CreateAttribute(attribute_name, Sdf.ValueTypeNames.Float)
        attribute.Set(value)
        written[attribute_name] = value
    if not written:
        return {"material": str(material.GetPath()), "source": source_name, "status": "no_constant_values"}
    prim.CreateAttribute("sensor_sim:source_material", Sdf.ValueTypeNames.String).Set(source_name)
    surface = record.get("surface") or record.get("shader") or ""
    prim.CreateAttribute("sensor_sim:source_surface", Sdf.ValueTypeNames.String).Set(str(surface))
    opacity = shader.GetInput("opacity")
    return {
        "material": str(material.GetPath()),
        "source": source_name,
        "status": "written",
        "written": written,
        "opacity_unchanged": None if not opacity else opacity.Get(),
    }


def _subset_materials(mesh_prim) -> list[UsdShade.Material]:
    materials = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(mesh_prim)):
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding()
        material = binding.GetMaterial() if binding else None
        materials.append(material)
    return materials


def assignments(census_rows: list[dict], stage: Usd.Stage, records: dict) -> list[dict]:
    rows = []
    for row in census_rows:
        path = row.get("usd_path") or ""
        names = list(row.get("materials") or [])
        if not path or not names:
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or prim.GetTypeName() != "Mesh":
            rows.append({"usd_path": path, "status": "mesh_missing"})
            continue
        subset_materials = _subset_materials(prim)
        if subset_materials and len(subset_materials) != len(names):
            rows.append({"usd_path": path, "status": "slot_count_mismatch", "blend_slots": len(names), "usd_subsets": len(subset_materials)})
            continue
        targets = subset_materials
        if not targets:
            binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
            material = binding.GetMaterial() if binding else None
            if len(names) != 1 or material is None:
                rows.append({"usd_path": path, "status": "no_single_material"})
                continue
            targets = [material]
        for name, material in zip(names, targets):
            if material is None:
                rows.append({"usd_path": path, "source": name, "status": "unbound_subset"})
                continue
            if material_prefix(name) != material_prefix(material.GetPrim().GetName()):
                rows.append({"usd_path": path, "source": name, "material": material.GetPrim().GetName(), "status": "slot_name_mismatch"})
                continue
            record = records.get(name)
            if record is None:
                rows.append({"usd_path": path, "source": name, "status": "source_missing"})
                continue
            if record.get("shader") not in {"principled", "glass_bsdf"}:
                rows.append({"usd_path": path, "source": name, "status": "source_not_principled", "shader": record.get("shader")})
                continue
            rows.append(apply_record(material, record, name))
    return rows
