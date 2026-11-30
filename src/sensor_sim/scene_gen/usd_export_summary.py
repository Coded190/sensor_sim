"""Counts for a raw Infinigen USDC before any preservation pass."""

from __future__ import annotations

from pxr import Usd, UsdGeom, UsdLux, UsdShade

from sensor_sim.scene_gen.preview_surface import materialx_surface_paths


def _translation(prim) -> list[float]:
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = matrix.ExtractTranslation()
    return [float(translation[index]) for index in range(3)]


def _float_attr(prim, name: str):
    attribute = prim.GetAttribute(name)
    if not attribute or not attribute.HasAuthoredValue():
        return None
    value = attribute.Get()
    if value is None:
        return None
    return float(value)


# Applied to every later Infinigen room. Kitchen is the measured example, not a special case.
GENERAL_USD_CONVERSIONS = [
    "Bake procedural graphs to one albedo, roughness, and normal per object. Do not bake Cycles glossy, transmission, or emit passes.",
    "UsdPreviewSurface on outputs:surface only. Do not author a MaterialX surface.",
    "Clearcoat and clearcoat roughness come from every Principled slot. Emission is Emission Color times Emission Strength when that strength is above 0.",
    "Sheen and transmission have no Preview Surface input. Store them as custom attributes.",
    "Glass, translucent, and lamp-bulb opacity is 0.2, opacity threshold 0, opacity mode transparent, metallic 0, ior 1.5, roughness 0.02. A subset at opacity 0 makes RTX drop the whole mesh, so that glass subset becomes its own mesh.",
    "Other opacity-0 shaders take the blend alpha when that alpha is not 0.",
    "Point lights undo adjust_wattages and store energy divided by pi. Area lights stay energy divided by pi. A viewport-hidden light reports matrix_world at the origin; place it with parent times parent_inverse times basis. Window area lights are Cycles portals and belong on the window, not the origin.",
    "Delete the placeholders collection. Do not export those boxes.",
    "Bake the Nishita world to an equirectangular HDR and set the DomeLight texture to that file at intensity 1, exposure 0, color (1, 1, 1), normalize off. Do not leave color_204204204.hdr. Do not add a second distant sun. Blender displays that bake with Environment Texture rotation (0, 0, 0). Isaac's dome needs rotateXYZ (0, 45, 0) for the same pixels to send the sun through the shades; the exported (90, 0, 90) does not. Isaac film ISO 100 quantizes that intensity-1 dome to a few counts, so the 8-bit frame uses film ISO 51200.",
]


def scene_consumers() -> dict:
    """Which program reads each USD type. The sky is the one that splits."""
    return {
        "UsdGeom.Mesh": {"blender": "mesh", "isaac": "RTX mesh"},
        "UsdShade.Material": {"blender": "Principled approximation of UsdPreviewSurface", "isaac": "RTX UsdPreviewSurface. No MaterialX terminal."},
        "UsdGeom.Camera": {"blender": "camera", "isaac": "pinhole camera from the same matrix"},
        "UsdLux.SphereLight": {"blender": "point lamp, watts = intensity times pi", "isaac": "sphere light, intensity is energy divided by pi"},
        "UsdLux.RectLight": {"blender": "area lamp, watts = intensity times pi", "isaac": "rect light, intensity is energy divided by pi"},
        "UsdLux.DomeLight": {
            "blender": "World shader. The importer did not build one, so the sky is reconstructed from the dome HDR.",
            "isaac": "background, the same role as a Polyhaven EXR on a dome",
        },
    }


def summarize_usd_export(stage: Usd.Stage) -> dict:
    """Record light intensity, dome texture, opacity, and leftover placeholders.

    Mesh matching against the blend census is a separate report. This summary
    is the export's own light and material values.
    """
    lights = []
    for prim in stage.Traverse():
        type_name = prim.GetTypeName()
        if type_name not in {"SphereLight", "RectLight", "DiskLight", "DistantLight", "DomeLight", "CylinderLight"}:
            continue
        light = UsdLux.LightAPI(prim)
        row = {
            "path": str(prim.GetPath()),
            "type": type_name,
            "intensity": None if light.GetIntensityAttr().Get() is None else float(light.GetIntensityAttr().Get()),
            "normalize": bool(light.GetNormalizeAttr().Get()) if light.GetNormalizeAttr().HasAuthoredValue() else None,
            "translation_m": _translation(prim),
        }
        if type_name == "DomeLight":
            texture = UsdLux.DomeLight(prim).GetTextureFileAttr().Get()
            row["texture"] = "" if texture is None else str(texture.path)
            row["exposure"] = _float_attr(prim, "inputs:exposure")
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if "rotate" in op.GetOpName() and op.Get() is not None:
                    row["rotation_deg"] = [float(channel) for channel in op.Get()]
        if type_name == "RectLight":
            rect = UsdLux.RectLight(prim)
            row["width"] = None if rect.GetWidthAttr().Get() is None else float(rect.GetWidthAttr().Get())
            row["height"] = None if rect.GetHeightAttr().Get() is None else float(rect.GetHeightAttr().Get())
        if type_name == "SphereLight":
            radius = UsdLux.SphereLight(prim).GetRadiusAttr().Get()
            row["radius_m"] = None if radius is None else float(radius)
        lights.append(row)
    opacity_counts: dict[str, int] = {}
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        opacity = shader.GetInput("opacity")
        value = None if opacity is None or opacity.Get() is None else opacity.Get()
        key = "missing" if value is None else f"{float(value):.6g}"
        opacity_counts[key] = opacity_counts.get(key, 0) + 1
    placeholder_meshes = []
    oven_meshes = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        name = prim.GetName().lower()
        if "placeholder" in name or "bbox_placeholder" in name:
            placeholder_meshes.append(str(prim.GetPath()))
        if "ovenfactory" in name:
            oven_meshes.append(str(prim.GetPath()))
    return {
        "default_prim": "" if not stage.GetDefaultPrim() else str(stage.GetDefaultPrim().GetPath()),
        "lights": lights,
        "light_counts": {kind: sum(1 for row in lights if row["type"] == kind) for kind in sorted({row["type"] for row in lights})},
        "opacity_counts": opacity_counts,
        "placeholder_meshes": placeholder_meshes,
        "oven_meshes": oven_meshes,
        "materialx_surfaces": materialx_surface_paths(stage),
    }


def scene_map_document(stage: Usd.Stage, *, usd_path: str) -> dict:
    """Prim counts plus the conversions that every later Infinigen USD import uses."""
    summary = summarize_usd_export(stage)
    type_counts: dict[str, int] = {}
    for prim in stage.Traverse():
        type_counts[prim.GetTypeName()] = type_counts.get(prim.GetTypeName(), 0) + 1
    dome = next((row for row in summary["lights"] if row["type"] == "DomeLight"), None)
    return {
        "usd": usd_path,
        "default_prim": summary["default_prim"],
        "type_counts": type_counts,
        "preview_surface_opacity": summary["opacity_counts"],
        "materialx_surfaces": summary["materialx_surfaces"],
        "placeholder_meshes": summary["placeholder_meshes"],
        "dome": dome,
        "light_counts": summary["light_counts"],
        "consumers": scene_consumers(),
        "conversions": GENERAL_USD_CONVERSIONS,
        "gray_hdr_is_not_the_sky": "color_204204204.hdr is the solid color usd_export writes when the world is a Nishita Sky Texture.",
    }
