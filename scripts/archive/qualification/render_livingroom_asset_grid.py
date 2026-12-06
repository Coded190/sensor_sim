"""Render six LivingRoom 21 assets with their stored material specs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, require_variant, write_rgb_png
from sensor_sim.scene_gen.material_spec import to_mitsuba

ROOT = Path("/home/cmoore/sensor_sim")
PACKAGE = ROOT / "dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba"
OUT = ROOT / "dataset/qualification/pipeline_section_snapshots/asset_library"
ASSETS = [
    "SofaFactory(531126)_spawn_asset(7530332)",
    "TVStandFactory(5163795)_spawn_asset(4643702)",
    "DeskLampFactory(3014638)_spawn_asset(5724932)",
    "LargeShelfFactory(4602177)_spawn_asset(4334937)",
    "RugFactory(7821653)_spawn_asset(8596520)",
    "LargePlantContainerFactory(8268414)_spawn_asset(7138732)",
]


def _bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    low = np.array([np.inf, np.inf, np.inf])
    high = np.array([-np.inf, -np.inf, -np.inf])
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("v "):
            continue
        point = np.array([float(value) for value in line.split()[1:4]])
        low = np.minimum(low, point)
        high = np.maximum(high, point)
    return low, high


def _scene(instance: dict) -> dict:
    import mitsuba as mi

    require_variant()
    lows = []
    highs = []
    shapes = {}
    for region in instance["regions"]:
        mesh = PACKAGE / region["mesh"]
        low, high = _bounds(mesh)
        lows.append(low)
        highs.append(high)
        shapes[f"part_{region['slot'].replace('.', '_')}"] = {
            "type": "obj",
            "filename": str(mesh.resolve()),
            "bsdf": to_mitsuba(region["spec"], package_root=PACKAGE),
        }
    low = np.min(np.stack(lows), axis=0)
    high = np.max(np.stack(highs), axis=0)
    center = (low + high) / 2.0
    extent = float(np.max(high - low))
    if extent <= 0:
        extent = 1.0
    eye = center + np.array([0.55 * extent, -1.6 * extent, 0.7 * extent])
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 5}},
        "sensor": {
            "type": "perspective",
            "fov": 35.0,
            "to_world": mi.ScalarTransform4f.look_at(origin=eye.tolist(), target=center.tolist(), up=[0.0, 0.0, 1.0]),
            "sampler": {"type": "independent"},
            "film": {"type": "hdrfilm", "width": 512, "height": 512, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        },
        "fill": {"type": "constant", "radiance": {"type": "rgb", "value": [0.35, 0.35, 0.35]}},
        "key": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.look_at(origin=(center + np.array([extent, -extent, extent * 1.2])).tolist(), target=center.tolist(), up=[0, 0, 1])
            @ mi.ScalarTransform4f.scale([0.45 * extent, 0.45 * extent, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [6.0, 6.0, 6.0]}},
        },
    }
    scene.update(shapes)
    return scene


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PACKAGE / "scene_manifest.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in manifest["instances"]}
    tiles = []
    report = []
    for asset_id in ASSETS:
        instance = by_id[asset_id]
        exr = OUT / f"{asset_id}.exr"
        png = OUT / f"{asset_id}.png"
        render_stokes(_scene(instance), exr, 128, 1)
        write_rgb_png(exr, png)
        tiles.append((asset_id.split("(")[0], Image.open(png).convert("RGB")))
        report.append({"asset_id": asset_id, "regions": len(instance["regions"]), "png": str(png), "spp": 128, "resolution": [512, 512]})
        print(f"event=asset_rendered asset={asset_id}", flush=True)
    cell_w, cell_h = 512, 548
    grid = Image.new("RGB", (cell_w * 3, cell_h * 2), (18, 18, 18))
    draw = ImageDraw.Draw(grid)
    for index, (label, image) in enumerate(tiles):
        column, row = index % 3, index // 3
        x, y = column * cell_w, row * cell_h
        grid.paste(image, (x, y))
        draw.text((x + 8, y + 518), label, fill=(240, 240, 240))
    destination = OUT / "grid.png"
    grid.save(destination)
    (OUT / "grid_report.json").write_text(json.dumps({"source": str(PACKAGE / "scene_manifest.json"), "assets": report, "grid": str(destination)}, indent=2) + "\n")
    print(f"event=grid path={destination}", flush=True)


if __name__ == "__main__":
    main()
