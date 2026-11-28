"""UsdPreviewSurface values RTX can draw.

OpenUSD Exchange defines glass as a Preview Surface with opacity 0.2, not 0.
Opacity 0 is legal and means invisible. Isaac Sim draws fractional opacity when
/rtx/pathtracing/fractionalCutoutOpacity is enabled.
"""

from __future__ import annotations

import math

from pxr import Sdf, Usd, UsdLux, UsdShade

# usdex::core::defineGlassPreviewMaterial default.
GLASS_OPACITY = 0.2
# Blender 4.2 usd_writer_light.cc writes non-sun intensity as energy / pi.
_PI = math.pi


def _set_float(shader: UsdShade.Shader, name: str, value: float) -> None:
    shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)


def apply_official_glass(stage: Usd.Stage) -> int:
    """Replace invisible glass and translucent Preview Surfaces with the Exchange glass values."""
    written = 0
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        name = prim.GetParent().GetName().lower()
        if "glass" not in name and "translucent" not in name and "lamp_bulb" not in name:
            continue
        opacity = shader.GetInput("opacity")
        if opacity is None or opacity.Get() != 0:
            continue
        _set_float(shader, "opacity", GLASS_OPACITY)
        _set_float(shader, "opacityThreshold", 0.0)
        shader.CreateInput("opacityMode", Sdf.ValueTypeNames.Token).Set("transparent")
        _set_float(shader, "metallic", 0.0)
        ior = shader.GetInput("ior")
        if ior is None or ior.Get() is None or float(ior.Get()) < 1.0:
            _set_float(shader, "ior", 1.5)
        roughness = shader.GetInput("roughness")
        if roughness is None or roughness.Get() is None:
            _set_float(shader, "roughness", 0.02)
        written += 1
    return written


def restore_authored_opacity(stage: Usd.Stage, source_alpha: dict[str, float]) -> int:
    """Write the blend alpha when USD opacity is 0 and the source alpha is not.

    Glass and translucent shaders are handled by apply_official_glass. This
    restores materials such as bone, whose Principled alpha is 1.
    """
    written = 0
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        opacity = shader.GetInput("opacity")
        if opacity is None or opacity.Get() != 0:
            continue
        name = prim.GetParent().GetName().lower()
        if "glass" in name or "translucent" in name or "lamp_bulb" in name:
            continue
        alpha = source_alpha.get(prim.GetParent().GetName())
        if alpha is None or alpha == 0:
            continue
        _set_float(shader, "opacity", float(alpha))
        written += 1
    return written


def blender_usd_intensity(energy: float) -> float:
    """Intensity Blender's USD writer stores before the Omniverse wattage rewrite."""
    return float(energy) / _PI


def _light_key(name: str) -> str:
    characters = "".join(character if character.isalnum() else "_" for character in name)
    while "__" in characters:
        characters = characters.replace("__", "_")
    return characters.strip("_")


def restore_point_intensities(stage: Usd.Stage, energy_by_name: dict[str, float]) -> dict[str, float]:
    """Replace Omniverse-adjusted sphere intensities with energy / pi."""
    wanted = {_light_key(name): energy for name, energy in energy_by_name.items()}
    written = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "SphereLight":
            continue
        energy = wanted.get(_light_key(prim.GetName()))
        if energy is None:
            continue
        intensity = blender_usd_intensity(energy)
        UsdLux.LightAPI(prim).GetIntensityAttr().Set(intensity)
        written[prim.GetName()] = intensity
    return written


def use_baked_world(stage: Usd.Stage, texture_path: str = "textures/world.hdr") -> dict:
    """Point the dome at the Nishita bake and use it at full strength.

    The bake already includes the world background strength of 1. The 0.25
    intensity on the stage is the unused gray Background node, not the sky.
    """
    path = retarget_dome(stage, texture_path)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/env_light"))
    dome.GetIntensityAttr().Set(1.0)
    return {"texture": path, "intensity": float(dome.GetIntensityAttr().Get())}


def materialx_surface_paths(stage: Usd.Stage) -> list[str]:
    """Materials whose MaterialX surface output is connected.

    Isaac Sim 5.1 binds that output ahead of Preview Surface and can render
    the mesh black when the MaterialX-to-MDL translation fails.
    """
    connected = []
    for prim in stage.Traverse():
        material = UsdShade.Material(prim)
        if not material:
            continue
        output = material.GetSurfaceOutput("mtlx")
        if output and output.HasConnectedSource():
            connected.append(str(prim.GetPath()))
    return connected


def retarget_dome(stage: Usd.Stage, texture_path: str) -> str:
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/env_light"))
    if not dome.GetPrim().IsValid():
        raise RuntimeError("missing /World/env_light")
    dome.GetTextureFileAttr().Set(Sdf.AssetPath(texture_path))
    return str(dome.GetTextureFileAttr().Get().path)
