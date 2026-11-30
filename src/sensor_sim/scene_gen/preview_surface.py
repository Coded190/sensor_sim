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


def _preview_opacity(material: UsdShade.Material) -> float | None:
    shader = UsdShade.Shader(material.GetPrim().GetChild("Principled_BSDF"))
    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
        for child in material.GetPrim().GetChildren():
            candidate = UsdShade.Shader(child)
            if candidate and candidate.GetIdAttr().Get() == "UsdPreviewSurface":
                shader = candidate
                break
    opacity = None if not shader else shader.GetInput("opacity")
    if opacity is None or opacity.Get() is None:
        return None
    return float(opacity.Get())


def zero_opacity_subsets(stage: Usd.Stage) -> list[dict]:
    """materialBind subsets whose Preview Surface opacity is 0.

    RTX drops every fragment of the parent mesh when one of these subsets is 0.
    """
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "GeomSubset":
            continue
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
        if not binding:
            continue
        opacity = _preview_opacity(binding)
        if opacity != 0:
            continue
        rows.append(
            {
                "mesh": prim.GetParent().GetName(),
                "subset": prim.GetName(),
                "material": binding.GetPrim().GetName(),
            }
        )
    return rows


def protect_parent_meshes(stage: Usd.Stage) -> dict:
    """Keep an opacity-0 subset from blanking its parent mesh.

    Glass, translucent, and lamp-bulb shaders are left for apply_official_glass.
    Every other opacity-0 Preview Surface is raised to 1, which is the Principled
    alpha on the bone and tile shaders this export wrote as 0. A subset that is
    still 0 after that is moved onto its own mesh.
    """
    from sensor_sim.scene_gen.mesh_draw_repair import detach_subset_as_mesh

    raised = 0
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
        _set_float(shader, "opacity", 1.0)
        raised += 1
    split = []
    for row in list(zero_opacity_subsets(stage)):
        split.append(detach_subset_as_mesh(stage, row["mesh"], row["subset"]))
    return {"raised_to_one": raised, "split_meshes": split, "opacity_zero_subsets_remaining": zero_opacity_subsets(stage)}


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


def composed_world_matrix(parent, parent_inverse, basis):
    """World matrix of a parented object, including one whose viewport matrix is stale.

    Blender reports matrix_world as the origin for an object with hide_viewport
    set, even when parent @ parent_inverse @ basis is somewhere else. The
    window area lights are Cycles portals created that way.
    """
    import numpy as np

    return np.asarray(parent, dtype=np.float64) @ np.asarray(parent_inverse, dtype=np.float64) @ np.asarray(basis, dtype=np.float64)


def stale_hidden_origin(reported_translation, composed_translation, tolerance_m: float = 1e-4) -> bool:
    """True when the reported world translation is the origin and the composed one is not."""
    import numpy as np

    reported = np.asarray(reported_translation, dtype=np.float64)
    composed = np.asarray(composed_translation, dtype=np.float64)
    return float(np.linalg.norm(reported)) <= tolerance_m and float(np.linalg.norm(composed)) > tolerance_m


def _gf_matrix_from_blender(matrix):
    from pxr import Gf

    array = list(matrix)
    # Blender stores translation in the last column. Gf.Matrix4d is row-major
    # and stores translation in the last row, so this writes the transpose.
    return Gf.Matrix4d(
        float(array[0][0]), float(array[1][0]), float(array[2][0]), float(array[3][0]),
        float(array[0][1]), float(array[1][1]), float(array[2][1]), float(array[3][1]),
        float(array[0][2]), float(array[1][2]), float(array[2][2]), float(array[3][2]),
        float(array[0][3]), float(array[1][3]), float(array[2][3]), float(array[3][3]),
    )


def rect_matrices_from_view(lights: list[dict]) -> dict:
    """Area-light matrices from a blend census.

    The census must store composed_matrix. matrix_world is the origin while
    hide_viewport is set, so it is not a placement.
    """
    matrices = {}
    for light in lights:
        if light.get("blender_type") != "AREA":
            continue
        matrix = light.get("composed_matrix")
        if matrix is None:
            continue
        matrices[_light_key(str(light["name"]))] = matrix
    return matrices


def mark_cycle_portals(stage: Usd.Stage, lights: list[dict]) -> list[str]:
    """Record which RectLights were Cycles portals. Intensity is left unchanged."""
    from pxr import Sdf

    portals = {
        _light_key(str(light["name"])): bool(light.get("is_portal"))
        for light in lights
        if light.get("blender_type") == "AREA"
    }
    marked = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "RectLight":
            continue
        flag = portals.get(_light_key(prim.GetName()))
        if flag is None:
            continue
        prim.CreateAttribute("sensor_sim:cycles_portal", Sdf.ValueTypeNames.Bool).Set(flag)
        if flag:
            marked.append(prim.GetName())
    return marked


def preserved_export_problems(stage: Usd.Stage, view: dict) -> list[str]:
    """Problems that mean a later scene did not get the kitchen lighting corrections.

    Area lights must sit on the composed parent transform. Point lights must be
    energy/pi, which undoes adjust_wattages. The dome must be the Nishita bake
    at intensity 1, not color_204204204.hdr. A Cycles portal stays an emitter
    at that intensity and is marked sensor_sim:cycles_portal.
    """
    import numpy as np
    from pxr import UsdGeom

    problems = []
    if materialx_surface_paths(stage):
        problems.append("materialx_surface")
    if zero_opacity_subsets(stage):
        problems.append("opacity_zero_subset")
    try:
        dome = dome_light(stage)
    except RuntimeError as exc:
        problems.append(str(exc))
        dome = None
    if dome is not None:
        asset = dome.GetTextureFileAttr().Get()
        texture = "" if asset is None else str(asset.path)
        if "world.hdr" not in texture or "color_204204204" in texture:
            problems.append(f"dome_texture={texture}")
        intensity = float(dome.GetIntensityAttr().Get() or 0.0)
        if abs(intensity - 1.0) > 1e-4:
            problems.append(f"dome_intensity={intensity}")
    lights_by_key = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() in {"RectLight", "SphereLight"}:
            lights_by_key.setdefault(_light_key(prim.GetName()), prim)
    for light in view.get("lights") or []:
        if light.get("hide_render"):
            continue
        key = _light_key(str(light["name"]))
        prim = lights_by_key.get(key)
        if light.get("blender_type") == "POINT":
            if prim is None:
                problems.append(f"point_missing name={light['name']}")
                continue
            got = float(UsdLux.LightAPI(prim).GetIntensityAttr().Get() or 0.0)
            want = blender_usd_intensity(float(light["energy_w"]))
            if abs(got - want) > max(1e-3, 0.02 * want):
                problems.append(f"point_intensity name={light['name']} got={got} want={want}")
        if light.get("blender_type") != "AREA":
            continue
        matrix = light.get("composed_matrix")
        if matrix is None:
            problems.append(f"area_matrix_missing name={light['name']}")
            continue
        if prim is None:
            problems.append(f"area_missing name={light['name']}")
            continue
        want = np.asarray(matrix, dtype=np.float64)[:3, 3]
        translation = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()
        got = np.asarray([translation[i] for i in range(3)], dtype=np.float64)
        if float(np.linalg.norm(got - want)) > 1e-3:
            problems.append(f"area_translation name={light['name']} got={got.tolist()} want={want.tolist()}")
        if light.get("is_portal") and prim.GetAttribute("sensor_sim:cycles_portal").Get() is not True:
            problems.append(f"portal_unmarked name={light['name']}")
    return problems


def place_rect_lights(stage: Usd.Stage, matrices_by_key: dict) -> list[dict]:
    """Move RectLights onto the composed Blender transform.

    matrices_by_key is keyed by the sanitized light name. Width and height stay
    1; the scale in the matrix is the window size.
    """
    from pxr import UsdGeom

    moved = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "RectLight":
            continue
        matrix = matrices_by_key.get(_light_key(prim.GetName()))
        if matrix is None:
            continue
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp().Set(_gf_matrix_from_blender(matrix))
        translation = xform.ComputeLocalToWorldTransform(0).ExtractTranslation()
        moved.append({"name": prim.GetName(), "translation_m": [float(translation[i]) for i in range(3)]})
    return moved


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
    dome = dome_light(stage)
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


def dome_light(stage: Usd.Stage) -> UsdLux.DomeLight:
    """The scene dome. /World/env_light is the Infinigen name; one other dome is accepted."""
    known = stage.GetPrimAtPath("/World/env_light")
    if known.IsValid() and known.GetTypeName() == "DomeLight":
        return UsdLux.DomeLight(known)
    found = [prim for prim in stage.Traverse() if prim.GetTypeName() == "DomeLight"]
    if len(found) != 1:
        raise RuntimeError(f"reason=dome_count count={len(found)}")
    return UsdLux.DomeLight(found[0])


def retarget_dome(stage: Usd.Stage, texture_path: str) -> str:
    dome = dome_light(stage)
    dome.GetTextureFileAttr().Set(Sdf.AssetPath(texture_path))
    return str(dome.GetTextureFileAttr().Get().path)
