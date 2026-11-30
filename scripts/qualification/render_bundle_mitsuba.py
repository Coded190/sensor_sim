"""Render one normalized room bundle to Mitsuba RGB and Stokes panels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "scripts/qualification"))

from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, require_variant, write_rgb_png
from sensor_sim.scene_gen.usd_to_mitsuba import adapt
from write_stokes_panels import write_panels


def _recorded_unbound(bundle: Path, manifest: dict) -> set[str]:
    """Shells with no source material may stay unbound. A textured mesh may not."""
    allowed: set[str] = set()
    census_path = bundle / "export_census.json"
    if census_path.is_file():
        census = json.loads(census_path.read_text(encoding="utf-8"))
        allowed.update(row["name"].replace("/", "_").replace(".", "_").replace("-", "_") for row in census["objects"] if row.get("reason") == "no_material" and row.get("status") == "exported")
    reduction = bundle / "reduction_report.json"
    if reduction.is_file():
        report = json.loads(reduction.read_text(encoding="utf-8"))
        allowed.update("".join(character if character.isalnum() or character == "_" else "_" for character in row["name"]) for row in report.get("kept") or [] if not row.get("albedo"))
    allowed.update(material["id"] for material in manifest["materials"] if material.get("fallback_reason") == "no_bound_material" and str(material["id"]).endswith("_exterior"))
    return {material["id"] for material in manifest["materials"] if material["id"] in allowed}


def main() -> None:
    room = sys.argv[1]
    bundle = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "dataset/qualification/pipeline_section_snapshots/room_import" / room / "bundle"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else bundle.parent / "mitsuba"
    exposure_stops = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle / "room_scene_manifest.json").read_text(encoding="utf-8"))
    scene = adapt(bundle, out, manifest=manifest, variant="cuda_ad_spectral_polarized", recorded_unbound=_recorded_unbound(bundle, manifest))
    exr = out / "render.exr"
    stokes = render_stokes(scene, exr, 64, 7, replace_nonfinite=True)
    require_variant()
    import mitsuba as mi

    bitmap = np.array(mi.Bitmap(str(exr)))
    rgb = bitmap[:, :, :3]
    png_report = write_rgb_png(exr, out / "rgb.png", exposure_stops=exposure_stops)
    report = {
        "status": "rendered",
        "spp": 64,
        "resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
        "mean_rgb": [float(value) for value in rgb.mean(axis=(0, 1))],
        "std_rgb": [float(value) for value in rgb.std(axis=(0, 1))],
        "variant": "cuda_ad_spectral_polarized",
        "packed": "unavailable_plugin_not_in_mitsuba_3_9_1",
        "nonfinite_pixel_count": stokes.get("nonfinite_pixel_count", 0),
        "nonfinite_coordinates": stokes.get("nonfinite_coordinates", []),
        "nonfinite_pixels_replaced": stokes.get("nonfinite_pixels_replaced", 0),
        "replace_nonfinite": True,
        "replace_nonfinite_scope": "diagnostic_render_only",
        "review_png": png_report,
        "exr_linear_unscaled": True,
    }
    write_panels(exr, out)
    (out / "render_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=bundle_mitsuba room={room} mean_rgb={report['mean_rgb']} exposure_stops={exposure_stops}", flush=True)


if __name__ == "__main__":
    main()
