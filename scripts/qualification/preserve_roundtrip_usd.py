"""Copy a raw Infinigen USDC and write the Preview Surface values it drops.

Sheen and transmission stay custom attributes. No MaterialX surface is added.
The raw USDC is not modified.

    .venv/bin/python scripts/qualification/preserve_roundtrip_usd.py \
        raw.usdc export_census.json principled.json view.json world.hdr preserved_dir
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from pxr import Usd

from sensor_sim.scene_gen.export_census import read_blend_census
from sensor_sim.scene_gen.preview_surface import (
    apply_official_glass,
    materialx_surface_paths,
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
    _scene_id, rows = read_blend_census(census_path)
    records = json.loads(principled_path.read_text(encoding="utf-8"))["materials"]
    view = json.loads(view_path.read_text(encoding="utf-8"))
    energy = {light["name"]: light["energy_w"] for light in view["lights"] if light["blender_type"] == "POINT" and not light["hide_render"]}
    material_rows = assignments(rows, stage, records)
    glass = apply_official_glass(stage)
    lights = restore_point_intensities(stage, energy)
    dome = use_baked_world(stage, "textures/world.hdr")
    after = materialx_surface_paths(stage)
    if after:
        raise SystemExit(f"reason=materialx_surface count={len(after)}")
    stage.GetRootLayer().Save()
    summary = summarize_usd_export(Usd.Stage.Open(str(stage_path)))
    emission_written = sum(1 for row in material_rows if "emissiveColor" in (row.get("written") or {}))
    report = {
        "raw_usdc": str(raw),
        "preserved_usdc": str(stage_path),
        "materialx_before": before,
        "materialx_after": after,
        "glass_shaders_written": glass,
        "point_lights": lights,
        "dome": dome,
        "emission_shaders_written": emission_written,
        "material_rows": material_rows,
        "summary": summary,
    }
    (destination / "preserve_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=preserve_usd glass={glass} point_lights={len(lights)} "
        f"emission={emission_written} materialx={len(after)} dome={dome['texture']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
