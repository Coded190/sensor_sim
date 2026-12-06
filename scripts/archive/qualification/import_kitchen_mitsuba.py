"""Import the preserved kitchen USDC into a Mitsuba bundle. The USDC is not modified.

The bundle is a copy. Lights and the dome are read from that copy. The PNG uses
exposure_stops=3, which multiplies linear radiance by 2**3 before the 8-bit
sRGB write. mean_rgb_png is the arithmetic mean of those 8-bit channels.
mean_rgb_exr is the mean of the unscaled linear EXR and is not comparable to
the Cycles PNG.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.scene_gen.room_bundle import manifest_from_stage, normalize_bundle, write_manifest

SOURCE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/preserved/export_scene.usdc"
VIEW = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_view.json"
DESTINATION = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba"
PYTHON = Path("/home/cmoore/sensor_sim/.venv/bin/python")


def _camera(view: dict) -> dict:
    camera = view["camera"]
    return {
        "id": camera["name"],
        "origin_m": camera["origin_m"],
        "forward": camera["forward"],
        "up": camera["up"],
        "lens_mm": camera["lens_mm"],
        "sensor_width_mm": camera["sensor_width_mm"],
        "sensor_height_mm": camera["sensor_height_mm"],
        "sensor_fit": camera.get("sensor_fit", "AUTO"),
        "resolution": view["infinigen_render_settings"]["resolution"],
        "clip": [camera["clip_start_m"], camera["clip_end_m"]],
    }


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"reason=missing_usd path={SOURCE}")
    bundle = DESTINATION / "bundle"
    if (bundle / "scene.usdc").exists():
        raise SystemExit(f"reason=bundle_exists path={bundle}")
    before = SOURCE.stat().st_mtime_ns
    view = json.loads(VIEW.read_text(encoding="utf-8"))
    print(f"event=kitchen_mitsuba_normalize source={SOURCE}", flush=True)
    normalize_bundle(SOURCE, bundle, [SOURCE.parent])
    if SOURCE.stat().st_mtime_ns != before:
        raise SystemExit("reason=source_usd_modified")
    manifest = manifest_from_stage(
        bundle,
        {"scene": {"name": "Kitchen_full_33", "source_usd": str(SOURCE)}, "cameras": [_camera(view)]},
    )
    write_manifest(bundle, manifest)
    portals = sum(1 for light in manifest["lights"] if light.get("cycles_portal") and not light.get("included", True))
    print(
        f"event=kitchen_mitsuba_manifest prototypes={len(manifest['geometry_prototypes'])} lights={len(manifest['lights'])} portals_excluded={portals} dome={manifest['environment'].get('filename')}",
        flush=True,
    )
    render = subprocess.run(
        [str(PYTHON), str(ROOT / "scripts/qualification/render_bundle_mitsuba.py"), "Kitchen_full_33", str(bundle), str(DESTINATION), "3"],
        check=False,
    )
    if render.returncode != 0:
        raise SystemExit(f"reason=render_failed code={render.returncode}")
    from PIL import Image

    png = DESTINATION / "rgb.png"
    image = np_image(png)
    report_path = DESTINATION / "render_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["mean_rgb_png"] = [float(value) for value in image.mean(axis=(0, 1))]
    report["mean_rgb_png_definition"] = "arithmetic mean of the 8-bit RGB channels after exposure_stops=3 and sRGB gamma"
    report["mean_rgb_exr"] = report["mean_rgb"]
    report["mean_rgb_exr_definition"] = "arithmetic mean of the unscaled linear EXR channels. Not comparable to the Cycles PNG."
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=kitchen_mitsuba_rendered png={png} mean_rgb_png={report['mean_rgb_png']} mean_rgb_exr={report['mean_rgb_exr']}", flush=True)


def np_image(path: Path):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


if __name__ == "__main__":
    main()
