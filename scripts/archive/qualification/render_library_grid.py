"""Render the candidate-index grid. Does not use can or table_dining."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, write_rgb_png
from sensor_sim.scene_gen.mesh_io import read_mesh

ROOT = Path("/home/cmoore/sensor_sim")
CANDIDATES = ROOT / "assets/candidates"
OUT = ROOT / "dataset/qualification/pipeline_section_snapshots/asset_library"
ASSETS = [
    ("infinigen2_bowl", "technically_validated"),
    ("infinigen2_table", "technically_validated"),
    ("infinigen_stable_desk", "technically_validated"),
    ("infinigen_stable_shelf", "technically_validated"),
    ("prop_chair", "renderer_validated"),
    ("prop_apple", "renderer_validated"),
]


def _bounds(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return vertices.min(axis=0), vertices.max(axis=0)


def _triangle_obj(source: Path, destination: Path) -> Path:
    """Rewrite n-gons as triangles. Mitsuba rejects OBJ lines longer than its buffer."""
    vertices: list[str] = []
    faces: list[list[int]] = []
    for raw in source.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("v "):
            vertices.append(raw)
        elif raw.startswith("f "):
            indexes = []
            for token in raw.split()[1:]:
                indexes.append(int(token.split("/")[0]))
            for offset in range(1, len(indexes) - 1):
                faces.append([indexes[0], indexes[offset], indexes[offset + 1]])
    lines = vertices + [f"f {a} {b} {c}" for a, b, c in faces]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _scene(obj_path: Path) -> dict:
    import mitsuba as mi

    from sensor_sim.scene_gen.indoor_mitsuba import require_variant

    require_variant()
    mesh = read_mesh(obj_path)
    vertices = np.asarray(mesh["vertices"], dtype=np.float64)
    low, high = _bounds(vertices)
    center = (low + high) / 2.0
    extent = float(np.max(high - low))
    if extent <= 0:
        extent = 1.0
    eye = center + np.array([0.0, -1.6 * extent, 0.55 * extent])
    return {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 4}},
        "sensor": {
            "type": "perspective",
            "fov": 35.0,
            "to_world": mi.ScalarTransform4f.look_at(origin=eye.tolist(), target=center.tolist(), up=[0.0, 0.0, 1.0]),
            "sampler": {"type": "independent"},
            "film": {"type": "hdrfilm", "width": 256, "height": 256, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        },
        "light": {"type": "constant", "radiance": {"type": "rgb", "value": [0.6, 0.6, 0.6]}},
        "key": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.look_at(origin=(center + np.array([extent, -extent, extent])).tolist(), target=center.tolist(), up=[0, 0, 1])
            @ mi.ScalarTransform4f.scale([0.4 * extent, 0.4 * extent, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [8.0, 8.0, 8.0]}},
        },
        "asset": {"type": "obj", "filename": str(obj_path.resolve()), "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.7, 0.7, 0.7]}}},
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index = json.loads((CANDIDATES / "index.json").read_text(encoding="utf-8"))
    tiles = []
    report = []
    for asset_id, expected in ASSETS:
        status = index["assets"][asset_id]["1.0.0"]["status"]
        if status != expected:
            raise SystemExit(f"reason=status_mismatch asset={asset_id} status={status} expected={expected}")
        source = CANDIDATES / asset_id / "1.0.0" / "geometry" / "render.obj"
        obj = _triangle_obj(source, OUT / f"{asset_id}.obj")
        exr = OUT / f"{asset_id}.exr"
        png = OUT / f"{asset_id}.png"
        render_stokes(_scene(obj), exr, 8, 1)
        write_rgb_png(exr, png)
        image = Image.open(png).convert("RGB")
        tiles.append((asset_id, status, image))
        report.append({"asset_id": asset_id, "status": status, "obj": str(source), "render_obj": str(obj), "png": str(png)})
        print(f"event=asset_rendered asset={asset_id} status={status}", flush=True)
    cell_w, cell_h = 256, 292
    grid = Image.new("RGB", (cell_w * 3, cell_h * 2), (18, 18, 18))
    draw = ImageDraw.Draw(grid)
    for index_cell, (asset_id, status, image) in enumerate(tiles):
        column, row = index_cell % 3, index_cell // 3
        x, y = column * cell_w, row * cell_h
        grid.paste(image, (x, y))
        draw.text((x + 8, y + 260), f"{asset_id}", fill=(240, 240, 240))
        draw.text((x + 8, y + 274), status, fill=(190, 190, 190))
    destination = OUT / "grid.png"
    grid.save(destination)
    (OUT / "grid_report.json").write_text(json.dumps({"assets": report, "grid": str(destination), "excluded": ["can", "table_dining", "prop_can", "prop_can_rough"]}, indent=2) + "\n")
    print(f"event=grid path={destination}", flush=True)


if __name__ == "__main__":
    main()
