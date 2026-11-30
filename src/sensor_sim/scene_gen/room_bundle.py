"""Normalize an official USDC export into one portable room bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from sensor_sim.scene_gen.room_scene_manifest import MATRIX_CONVENTION, SCHEMA, validate
from sensor_sim.scene_gen.light_units import area_radiance_from_watts, point_intensity_from_watts
from sensor_sim.scene_gen.usd_to_mitsuba import lights_from_stage, material_record_from_prim, read_stage_geometry


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_path(value) -> str:
    return value.path if hasattr(value, "path") else str(value)


TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".hdr", ".exr", ".tif", ".tiff", ".bmp", ".tga"}
USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}


def _candidate_files(raw: str, anchor: Path, search_roots: list[Path]) -> list[Path]:
    name = Path(raw).name
    relative = raw[2:] if raw.startswith("./") else raw
    candidates = []
    if Path(raw).is_absolute():
        candidates.append(Path(raw))
    candidates.append(anchor.parent / relative)
    candidates.append(anchor.parent / "textures" / name)
    for root in search_roots:
        candidates.append(Path(root) / relative)
        candidates.append(Path(root) / "textures" / name)
        candidates.append(Path(root) / name)
    return candidates


def _resolve_asset(raw: str, anchor: Path, search_roots: list[Path]) -> Path | None:
    return next((path for path in _candidate_files(raw, anchor, search_roots) if path.is_file()), None)


def _texture_leaf(source: Path, textures_dir: Path) -> str:
    """Keep two ``basecolor.png`` files from different parents distinct."""
    parent = source.parent.name
    leaf = source.name if parent in {"", "textures"} else f"{parent}_{source.name}"
    target = textures_dir / leaf
    if target.is_file() and file_sha256(target) != file_sha256(source):
        leaf = f"{parent}_{file_sha256(source)[:8]}_{source.name}"
    return leaf


def _package_texture(source: Path, textures_dir: Path) -> str:
    textures_dir.mkdir(parents=True, exist_ok=True)
    leaf = _texture_leaf(source, textures_dir)
    target = textures_dir / leaf
    if not target.is_file():
        shutil.copy2(source, target)
    return f"textures/{leaf}"


def _package_usd_layer(source: Path, dependencies_dir: Path) -> str:
    """Copy one external USD layer under ``usd_dependencies`` without flattening its parent."""
    dependencies_dir.mkdir(parents=True, exist_ok=True)
    parent = source.parent.name or "layer"
    destination_dir = dependencies_dir / parent
    destination_dir.mkdir(parents=True, exist_ok=True)
    target = destination_dir / source.name
    if target.is_file() and file_sha256(target) != file_sha256(source):
        target = destination_dir / f"{file_sha256(source)[:8]}_{source.name}"
    if not target.is_file():
        shutil.copy2(source, target)
    return target


def _dependency_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TEXTURE_SUFFIXES:
        return "texture"
    if suffix in USD_SUFFIXES:
        return "usd"
    return "other"


def _record(report: list[dict], **fields) -> None:
    report.append(fields)


def _rewrite_asset_value(raw: str, *, anchor: Path, bundle_root: Path, textures_dir: Path, search_roots: list[Path], owning_layer: str, prim_path: str, arc: str, report: list[dict], seen: set[str]) -> str | None:
    source = _resolve_asset(raw, anchor, search_roots)
    if source is None:
        _record(report, owning_layer=owning_layer, prim_path=prim_path, arc=arc, original_path=raw, resolved_path="", packaged_path="", kind="", reason="missing_file")
        return None
    resolved = str(source.resolve())
    kind = _dependency_kind(source)
    if kind == "texture":
        packaged = _package_texture(source, textures_dir)
        _record(report, owning_layer=owning_layer, prim_path=prim_path, arc=arc, original_path=raw, resolved_path=resolved, packaged_path=packaged, kind="texture", reason="")
        return packaged
    if kind == "usd":
        if resolved in seen:
            relative = _relative_to_anchor(bundle_root, anchor, source, textures_dir.parent / "usd_dependencies")
            _record(report, owning_layer=owning_layer, prim_path=prim_path, arc=arc, original_path=raw, resolved_path=resolved, packaged_path=relative, kind="usd", reason="cycle")
            return relative
        seen.add(resolved)
        copied = _package_usd_layer(source, bundle_root / "usd_dependencies")
        relative = Path(copied).resolve().relative_to(anchor.parent.resolve()).as_posix()
        _record(report, owning_layer=owning_layer, prim_path=prim_path, arc=arc, original_path=raw, resolved_path=resolved, packaged_path=relative, kind="usd", reason="")
        _rewrite_layer_file(copied, bundle_root, textures_dir, search_roots + [source.parent], report, seen)
        return relative
    packaged = _package_texture(source, textures_dir)
    _record(report, owning_layer=owning_layer, prim_path=prim_path, arc=arc, original_path=raw, resolved_path=resolved, packaged_path=packaged, kind="other", reason="")
    return packaged


def _relative_to_anchor(bundle_root: Path, anchor: Path, source: Path, dependencies_dir: Path) -> str:
    copied = _package_usd_layer(source, dependencies_dir)
    return Path(copied).resolve().relative_to(anchor.parent.resolve()).as_posix()


def _rewrite_layer_file(layer_path: Path, bundle_root: Path, textures_dir: Path, search_roots: list[Path], report: list[dict], seen: set[str]) -> None:
    """Rewrite composition arcs in a packaged layer. ``ExtractExternalReferences`` does not recurse."""
    from pxr import Sdf, Usd, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    if layer is None:
        return
    try:
        extracted = UsdUtils.ExtractExternalReferences(layer.realPath or layer.identifier)
    except Exception as exc:
        _record(report, owning_layer=str(layer_path), prim_path="", arc="extract_external_references", original_path="", resolved_path="", packaged_path="", kind="", reason=f"extract_failed:{exc}")
        extracted = None
    discovered = []
    if extracted:
        for group in extracted:
            discovered.extend(list(group or []))
    for raw in discovered:
        if not raw or raw.startswith("anon:"):
            continue
        _rewrite_asset_value(raw, anchor=layer_path, bundle_root=bundle_root, textures_dir=textures_dir, search_roots=search_roots, owning_layer=str(layer_path), prim_path="", arc="extracted_reference", report=report, seen=seen)
    _rewrite_specs(layer, layer_path, bundle_root, textures_dir, search_roots, report, seen)
    layer.Save()
    del Usd


def _replace_list(items, authored: str, packaged: str | None):
    if packaged is None:
        return items
    from pxr import Sdf

    updated = []
    for item in items:
        if getattr(item, "assetPath", None) == authored:
            updated.append(Sdf.Reference(packaged, item.primPath, item.layerOffset) if item.__class__.__name__ == "Reference" else Sdf.Payload(packaged, item.primPath, item.layerOffset))
        else:
            updated.append(item)
    return updated


def _rewrite_specs(layer, layer_path: Path, bundle_root: Path, textures_dir: Path, search_roots: list[Path], report: list[dict], seen: set[str]) -> None:
    from pxr import Sdf

    def walk(spec) -> None:
        for arc_name, listing in (("reference", spec.referenceList), ("payload", spec.payloadList)):
            for bucket in ("prependedItems", "appendedItems", "explicitItems"):
                current = list(getattr(listing, bucket))
                if not current:
                    continue
                rewritten = []
                for item in current:
                    packaged = _rewrite_asset_value(
                        item.assetPath,
                        anchor=layer_path,
                        bundle_root=bundle_root,
                        textures_dir=textures_dir,
                        search_roots=search_roots,
                        owning_layer=str(layer_path),
                        prim_path=str(spec.path),
                        arc=arc_name,
                        report=report,
                        seen=seen,
                    )
                    if packaged is None:
                        rewritten.append(item)
                    elif arc_name == "reference":
                        rewritten.append(Sdf.Reference(packaged, item.primPath, item.layerOffset))
                    else:
                        rewritten.append(Sdf.Payload(packaged, item.primPath, item.layerOffset))
                setattr(listing, bucket, rewritten)
        for child in spec.nameChildren:
            walk(child)

    for sublayer in list(layer.subLayerPaths):
        packaged = _rewrite_asset_value(sublayer, anchor=layer_path, bundle_root=bundle_root, textures_dir=textures_dir, search_roots=search_roots, owning_layer=str(layer_path), prim_path="", arc="sublayer", report=report, seen=seen)
        if packaged is not None:
            index = list(layer.subLayerPaths).index(sublayer)
            layer.subLayerPaths[index] = packaged
    for spec in layer.rootPrims:
        walk(spec)


def rewrite_asset_paths(stage, usd_path: Path, textures_dir: Path, search_roots: list[Path] | None = None) -> list[dict]:
    """Package shader textures and USD composition arcs beside the USDC.

    Textures are copied into ``textures/``. Two files that share a basename keep
    distinct names. External USD layers are copied under ``usd_dependencies/``
    only when the stage has one, and their paths are rewritten relative to the
    layer that authored them. ``UsdUtils.ExtractExternalReferences`` is consulted
    and does not recurse, so each discovered layer is opened until a cycle.
    """
    from pxr import Sdf, UsdUtils

    usd_path = Path(usd_path)
    textures_dir = Path(textures_dir)
    textures_dir.mkdir(parents=True, exist_ok=True)
    bundle_root = textures_dir.parent
    roots = [Path(root) for root in (search_roots or [])]
    report: list[dict] = []
    seen: set[str] = set()
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            type_name = attribute.GetTypeName()
            if type_name not in {Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray}:
                continue
            value = attribute.Get()
            if value is None:
                continue
            values = list(value) if type_name == Sdf.ValueTypeNames.AssetArray else [value]
            rewritten = []
            for item in values:
                raw = _asset_path(item)
                packaged = _rewrite_asset_value(
                    raw,
                    anchor=usd_path,
                    bundle_root=bundle_root,
                    textures_dir=textures_dir,
                    search_roots=roots,
                    owning_layer=str(usd_path),
                    prim_path=str(prim.GetPath()),
                    arc=attribute.GetName(),
                    report=report,
                    seen=seen,
                )
                rewritten.append(Sdf.AssetPath(packaged) if packaged else item)
            if type_name == Sdf.ValueTypeNames.AssetArray:
                attribute.Set(rewritten)
            elif rewritten:
                attribute.Set(rewritten[0])
        clips = prim.GetMetadata("clips") if prim.HasMetadata("clips") else None
        if clips:
            _record(report, owning_layer=str(usd_path), prim_path=str(prim.GetPath()), arc="value_clip", original_path=str(clips), resolved_path="", packaged_path="", kind="value_clip", reason="recorded")
    layer = stage.GetRootLayer()
    try:
        extracted = UsdUtils.ExtractExternalReferences(layer.realPath or layer.identifier)
    except Exception as exc:
        _record(report, owning_layer=str(usd_path), prim_path="", arc="extract_external_references", original_path="", resolved_path="", packaged_path="", kind="", reason=f"extract_failed:{exc}")
        extracted = None
    if extracted:
        known = {row.get("original_path") for row in report}
        for group in extracted:
            for raw in list(group or []):
                if not raw or raw in known or str(raw).startswith("anon:"):
                    continue
                _rewrite_asset_value(str(raw), anchor=usd_path, bundle_root=bundle_root, textures_dir=textures_dir, search_roots=roots, owning_layer=str(usd_path), prim_path="", arc="extracted_reference", report=report, seen=seen)
    _rewrite_specs(layer, usd_path, bundle_root, textures_dir, roots, report, seen)
    if not stage.GetDefaultPrim():
        world = stage.GetPrimAtPath("/World")
        if world:
            stage.SetDefaultPrim(world)
    return report


def dependency_failures(report: list[dict]) -> list[dict]:
    """Required files that were not packaged. Cycles are recorded and are not missing files."""
    return [row for row in report if row.get("reason") == "missing_file"]


def normalize_bundle(source_usd: Path, bundle: Path, search_roots: list[Path] | None = None) -> Path:
    """Copy the stage into ``bundle/scene.usdc`` and retarget texture assets.

    The stage is not flattened. Asset paths are rewritten to ``textures/<name>``
    relative to the USDC, including dome-light textures.
    """
    from pxr import Usd

    source_usd = Path(source_usd)
    bundle = Path(bundle)
    textures = bundle / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(source_usd))
    if stage is None:
        raise FileNotFoundError(f"reason=usd_open path={source_usd}")
    roots = [source_usd.parent, *list(search_roots or [])]
    report = rewrite_asset_paths(stage, source_usd, textures, roots)
    destination = bundle / "scene.usdc"
    stage.GetRootLayer().Export(str(destination))
    (bundle / "asset_path_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reopened = Usd.Stage.Open(str(destination))
    if reopened is None:
        raise RuntimeError("reason=normalized_stage_failed")
    return destination


def manifest_from_stage(bundle: Path, metadata: dict) -> dict:
    """Index the normalized stage. Geometry arrays stay out of the JSON."""
    from pxr import Usd, UsdGeom

    bundle = Path(bundle)
    stage = Usd.Stage.Open(str(bundle / "scene.usdc"))
    geometry = read_stage_geometry(stage, bundle)
    up_axis = UsdGeom.GetStageUpAxis(stage)
    meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    prototypes = []
    cache = []
    materials = []
    seen_materials = set()
    for prototype in geometry["prototypes"]:
        payload = {key: prototype.pop(key) for key in ("points", "faces", "uvs", "normals")}
        cache.append(payload)
        material_path = prototype.get("material_prim") or prototype["usd_path"]
        prim = stage.GetPrimAtPath(material_path)
        record = material_record_from_prim(prim, bundle)
        prototype["material_id"] = record["id"]
        if record["id"] not in seen_materials:
            seen_materials.add(record["id"])
            materials.append(record)
        prototypes.append(prototype)
    if not materials:
        materials.append({"id": "default", "albedo": [0.6, 0.6, 0.6], "roughness": 1.0, "metallic": 0.0, "transmission": 0.0, "polarization_class": "depolarizing_approximation", "fallback_reason": "no_authored_material"})
        for prototype in prototypes:
            prototype["material_id"] = "default"
    stage_lights, stage_environment = lights_from_stage(stage, bundle)
    if stage_lights is None:
        lights = [_light_record(light) for light in metadata.get("lights", [])]
        environment = metadata.get("environment", {"type": "constant", "radiance": [0.0, 0.0, 0.0], "reason": "world_not_provided"})
    else:
        lights = stage_lights
        environment = stage_environment or metadata.get("environment", {"type": "constant", "radiance": [0.0, 0.0, 0.0], "reason": "dome_not_on_stage"})
    textures = []
    for path in sorted((bundle / "textures").glob("*")):
        if not path.is_file():
            continue
        textures.append({"id": path.stem, "path": f"textures/{path.name}", "sha256": file_sha256(path), "role": _role(path.name), "color_space": "srgb" if path.stem.endswith("albedo") else "raw", "asset_status": "resolved"})
    manifest = {
        "schema": SCHEMA,
        "matrix_convention": MATRIX_CONVENTION,
        "scene": metadata.get("scene", {"name": bundle.parent.name}),
        "stage": {"file": "scene.usdc", "encoding": "usdc", "up_axis": up_axis, "meters_per_unit": meters},
        "geometry_prototypes": prototypes,
        "instances": geometry["instances"],
        "materials": metadata.get("materials") or materials,
        "material_bindings": [],
        "textures": textures,
        "cameras": metadata["cameras"],
        "lights": lights,
        "environment": environment,
        "omissions": metadata.get("omissions", []),
        "validation": {"prototype_count": len(prototypes), "instance_count": len(geometry["instances"])},
        "_geometry": cache,
    }
    validate({key: value for key, value in manifest.items() if key != "_geometry"})
    return manifest


def _light_record(light: dict) -> dict:
    """Map one evaluated Blender light into manifest units. Origin lights stay included."""
    if light.get("type") in {"point", "area", "directional"} and "blender_type" not in light:
        return light
    kind = str(light.get("blender_type") or light.get("type") or "")
    color = [float(channel) for channel in (light.get("color") or [1.0, 1.0, 1.0])]
    energy = float(light.get("energy") or 0.0)
    base = {"id": light.get("id") or "light", "color": color, "energy_w": energy, "polarization": "unpolarized", "origin_m": light.get("origin_m")}
    if kind == "POINT":
        base.update({"type": "point", "position": light["origin_m"], "intensity": point_intensity_from_watts(energy), "included": True, "reason": "", "conversion": "isotropic_power_over_4pi"})
        return base
    if kind == "AREA":
        size = float(light.get("size") or 1.0)
        area = size * float(light.get("size_y") or size)
        radiance = area_radiance_from_watts(energy, area)
        base.update({"type": "area", "matrix": light["matrix_world"], "radiance": [channel * radiance for channel in color], "included": True, "reason": "", "conversion": "lambertian_power_over_area_pi"})
        return base
    if kind == "SUN":
        matrix = light["matrix_world"]
        base.update({"type": "directional", "direction": [-matrix[0][2], -matrix[1][2], -matrix[2][2]], "irradiance": energy, "included": True, "reason": "sun_energy_used_as_irradiance", "conversion": "sun_energy_as_irradiance"})
        return base
    base.update({"type": kind.lower() or "unsupported", "included": False, "reason": f"unsupported_{kind}"})
    return base


def _role(name: str) -> str:
    for role in ("albedo", "roughness", "metallic", "normal"):
        if role in name:
            return role
    return "unknown"


def write_manifest(bundle: Path, manifest: dict) -> Path:
    payload = {key: value for key, value in manifest.items() if key != "_geometry"}
    path = Path(bundle) / "room_scene_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
