"""Copy a raw Infinigen USDC and write the Preview Surface values it drops.

This is the repair stage of export_infinigen_room.py. Sheen and transmission
stay custom attributes. No MaterialX surface is added. The raw USDC is not
modified. A blend-object census without usd_path values is matched here.

    .venv/bin/python scripts/qualification/preserve_roundtrip_usd.py \
        raw.usdc blend_objects.json principled.json view.json world.hdr preserved_dir
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from pxr import Usd

from sensor_sim.scene_gen.export_census import build_census, read_blend_census, usd_mesh_index
from sensor_sim.scene_gen.preview_surface import (
    apply_official_glass,
    mark_cycle_portals,
    materialx_surface_paths,
    place_rect_lights,
    preserved_export_problems,
    protect_parent_meshes,
    rect_matrices_from_view,
    restore_point_intensities,
    use_baked_world,
)
from sensor_sim.scene_gen.restore_principled import assignments
from sensor_sim.scene_gen.usd_export_summary import summarize_usd_export


def main() -> None:
    raw, census_path, principled_path, view_path, world_hdr, destination = [Path(item) for item in sys.argv[1:]]
    if destination.exists():
        raise SystemExit(f"reason=destination_exists path={destination}")
    shutil.copytree(raw.parent, destination)
    stage_path = destination / raw.name
    textures = destination / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    shutil.copy2(world_hdr, textures / "world.hdr")
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise SystemExit(f"reason=usd_open path={stage_path}")
    before = materialx_surface_paths(stage)
    scene_id, rows = read_blend_census(census_path)
    census_payload = None
    if not any(row.get("usd_path") for row in rows):
        census_payload = build_census(rows, usd_mesh_index(stage), scene_id=scene_id)
        rows = census_payload["objects"]
        if census_payload["missing_expected_meshes"]:
            names = [row["name"] for row in census_payload["missing_expected_meshes"]]
            raise SystemExit(f"reason=mesh_missing_from_usd count={len(names)} names={names[:8]}")
    records = json.loads(principled_path.read_text(encoding="utf-8"))["materials"]
    view = json.loads(view_path.read_text(encoding="utf-8"))
    energy = {light["name"]: light["energy_w"] for light in view["lights"] if light["blender_type"] == "POINT" and not light["hide_render"]}
    material_rows = assignments(rows, stage, records)
    glass = apply_official_glass(stage)
    opacity = protect_parent_meshes(stage)
    lights = restore_point_intensities(stage, energy)
    area_matrices = rect_matrices_from_view(view["lights"])
    area_lights = place_rect_lights(stage, area_matrices)
    portals = mark_cycle_portals(stage, view["lights"])
    dome = use_baked_world(stage, "textures/world.hdr")
    problems = preserved_export_problems(stage, view)
    if problems:
        raise SystemExit("reason=preserved_export_invalid " + " ".join(problems))
    stage.GetRootLayer().Save()
    summary = summarize_usd_export(Usd.Stage.Open(str(stage_path)))
    emission_written = sum(1 for row in material_rows if "emissiveColor" in (row.get("written") or {}))
    report = {
        "raw_usdc": str(raw),
        "preserved_usdc": str(stage_path),
        "materialx_before": before,
        "materialx_after": materialx_surface_paths(stage),
        "glass_shaders_written": glass,
        "opacity_guard": opacity,
        "point_lights": lights,
        "area_lights_placed": area_lights,
        "cycle_portals": portals,
        "dome": dome,
        "census": None if census_payload is None else {
            "matched": census_payload["successfully_matched_meshes"],
            "expected": census_payload["expected_exported_meshes"],
            "missing_expected": len(census_payload["missing_expected_meshes"]),
        },
        "problems": problems,
        "emission_shaders_written": emission_written,
        "material_rows": material_rows,
        "summary": summary,
    }
    (destination / "preserve_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=preserve_usd glass={glass} point_lights={len(lights)} area_lights={len(area_lights)} "
        f"portals={len(portals)} emission={emission_written} materialx={len(before)} dome={dome['texture']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
