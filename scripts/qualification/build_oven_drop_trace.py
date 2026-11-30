"""Write the Kitchen hop trace from the census, USDC, composed bounds, and baseline PNG.

Hop 5 uses the Kit dump from dump_composed_meshes.py. The blend is not opened.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

from sensor_sim.scene_gen.oven_drop_trace import (
    bake_hop,
    blend_hop,
    camera_hop,
    export_deletion_hop,
    first_absent,
    group_for,
    rtx_hop,
    spawn_hop,
    usdc_hop,
)

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "dataset/qualification/pipeline_section_snapshots/room_import/Kitchen_full_33/bundle"
CENSUS = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/export_census.json"
BASELINE = ROOT / "reports/scene_interop_audit/final/Kitchen_full_33/isaac/rgb_baseline.png"
COMPOSED = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/composed_meshes.json"
TRACE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/oven_drop_trace.json"
OVEN = "OvenFactory(2633656).spawn_asset(6227629)"
LOUVER = "LouverDoorFactory(3464363).spawn_asset(4)"
WALL = "kitchen_0_0_wall"


def _project(camera: dict):
    matrix = np.asarray(camera["matrix_world"], dtype=np.float64)
    width, height = camera["resolution"]
    fx = camera["lens_mm"] / camera["sensor_width_mm"] * width
    inverse = np.linalg.inv(matrix)
    return inverse, fx, width, height


def _pixels_from_points(points: np.ndarray, inverse: np.ndarray, fx: float):
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    depth = -local[:, 2]
    pixels = np.column_stack((fx * local[:, 0] / np.maximum(depth, 1e-6) + 0.0, 0.0 - fx * local[:, 1] / np.maximum(depth, 1e-6)))
    return pixels, depth


def _samples(points: np.ndarray, faces: np.ndarray, inverse: np.ndarray, fx: float, width: int, height: int):
    if len(faces) > 20000:
        faces = faces[:: max(1, len(faces) // 20000)]
    triangles = points[faces]
    flat, depth = _pixels_from_points(triangles.reshape(-1, 3), inverse, fx)
    pixels = flat.reshape(-1, 3, 2)
    depth = depth.reshape(-1, 3)
    pixels[:, :, 0] += width / 2.0
    pixels[:, :, 1] += height / 2.0
    span = pixels.max(axis=1) - pixels.min(axis=1)
    small = span.max(axis=1) <= 40
    samples = []
    depths = []
    if np.any(small):
        samples.append(pixels[small].mean(axis=1))
        depths.append(depth[small].mean(axis=1))
    large = np.nonzero(~small)[0]
    if len(large):
        chosen = large if len(large) <= 400 else large[:: max(1, len(large) // 400)]
        steps = np.linspace(0.05, 0.95, 8)
        grid = np.array([(u, v) for u in steps for v in steps if u + v < 1.0])
        bary = np.column_stack((1.0 - grid[:, 0] - grid[:, 1], grid[:, 0], grid[:, 1]))
        large_pixels = np.moveaxis(np.tensordot(bary, pixels[chosen], axes=([1], [1])), 0, 1)
        large_depth = (bary @ depth[chosen].T).T
        samples.append(large_pixels.reshape(-1, 2))
        depths.append(large_depth.reshape(-1))
    if not samples:
        return np.empty((0, 2)), np.empty((0,))
    pixels = np.concatenate(samples)
    depth = np.concatenate(depths)
    inside = (depth > 0.05) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    return pixels[inside], depth[inside]


def _albedo(stage, prim, folder: Path) -> list[float]:
    mesh = UsdGeom.Mesh(prim)
    subsets = UsdGeom.Subset.GetAllGeomSubsets(mesh)
    material = None
    if subsets:
        subset = max(subsets, key=lambda item: len(item.GetIndicesAttr().Get() or []))
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding()
        material = binding.GetMaterial() if binding else None
    if material is None:
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
        material = binding.GetMaterial() if binding else None
    if material is None or not material.GetPrim().IsValid():
        return [128.0, 128.0, 128.0]
    for child in material.GetPrim().GetChildren():
        shader = UsdShade.Shader(child)
        file_input = shader.GetInput("file") if shader else None
        value = file_input.Get() if file_input else None
        if value and str(value.path).endswith(".png"):
            image = np.asarray(Image.open(folder / value.path).convert("RGB"), dtype=np.float64)
            return image.mean(axis=(0, 1)).tolist()
    return [128.0, 128.0, 128.0]


def _usdc_record(prim) -> dict:
    mesh = UsdGeom.Mesh(prim)
    opacities = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding()
        material = binding.GetMaterial() if binding else None
        opacity = None
        if material:
            for child in material.GetPrim().GetChildren():
                shader = UsdShade.Shader(child)
                opacity_input = shader.GetInput("opacity") if shader else None
                if opacity_input and opacity_input.Get() is not None:
                    opacity = float(opacity_input.Get())
        opacities.append(opacity)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    return {
        "active": prim.IsActive(),
        "purpose": str(mesh.GetPurposeAttr().Get() or "default"),
        "subset_count": len(opacities),
        "opacities": opacities,
        "double_sided": bool(mesh.GetDoubleSidedAttr().Get()),
        "world_min": [float(box.GetMin()[i]) for i in range(3)],
        "world_max": [float(box.GetMax()[i]) for i in range(3)],
    }


def main() -> None:
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(str(BUNDLE / "scene.usdc"))
    camera = json.loads((BUNDLE / "room_scene_manifest.json").read_text(encoding="utf-8"))["cameras"][0]
    inverse, fx, width, height = _project(camera)
    baseline = np.asarray(Image.open(BASELINE).convert("RGB"), dtype=np.float64)
    composed_rows = json.loads(COMPOSED.read_text(encoding="utf-8"))["meshes"]
    composed = {row["name"]: row for row in composed_rows}
    cache = UsdGeom.XformCache()
    prepared = []
    for row in census["objects"]:
        if row.get("type") != "MESH":
            continue
        usd_path = row.get("usd_path") or ""
        prim = stage.GetPrimAtPath(usd_path) if usd_path else stage.GetPseudoRoot()
        record = _usdc_record(prim) if usd_path and prim.IsValid() and prim.GetTypeName() == "Mesh" else None
        pixels = np.empty((0, 2))
        depth = np.empty((0,))
        albedo = [128.0, 128.0, 128.0]
        if record and prim.IsValid():
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            faces = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
            world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            world_points = (np.concatenate([points, np.ones((len(points), 1))], axis=1) @ world)[:, :3]
            pixels, depth = _samples(world_points, faces, inverse, fx, width, height)
            albedo = _albedo(stage, prim, BUNDLE)
        prepared.append((row, record, pixels, depth, albedo))

    zbuf = np.full(height * width, np.inf)
    owners = np.full(height * width, -1, dtype=np.int32)
    covered = [set() for _ in prepared]
    for index, (_, _, pixels, depth, _) in enumerate(prepared):
        if len(pixels) == 0:
            continue
        flat = np.rint(pixels[:, 1]).astype(np.int64) * width + np.rint(pixels[:, 0]).astype(np.int64)
        flat = np.clip(flat, 0, height * width - 1)
        order = np.argsort(depth)
        flat, depth_sorted = flat[order], depth[order]
        _, unique = np.unique(flat, return_index=True)
        flat, depth_sorted = flat[unique], depth_sorted[unique]
        covered[index] = set(flat.tolist())
        nearer = depth_sorted < zbuf[flat]
        zbuf[flat[nearer]] = depth_sorted[nearer]
        owners[flat[nearer]] = index

    wall_index = next((index for index, (row, *_) in enumerate(prepared) if row["name"] == WALL), None)
    wall_pixels = np.argwhere(owners == wall_index) if wall_index is not None else np.empty((0, 1), dtype=np.int64)
    if len(wall_pixels):
        coords = np.column_stack((wall_pixels[:, 0] % width, wall_pixels[:, 0] // width))
        wall_gray = np.median(baseline[coords[:, 1], coords[:, 0]], axis=0)
    else:
        wall_gray = np.median(baseline.reshape(-1, 3), axis=0)

    traces = []
    for index, (row, record, pixels, depth, albedo) in enumerate(prepared):
        cover = covered[index]
        nearest = {int(pixel) for pixel in np.argwhere(owners == index)[:, 0].tolist()}
        occluded = 0.0 if not cover else 1.0 - (len(nearest) / len(cover))
        occluder = ""
        if cover and occluded > 0.5:
            other = Counter(int(owners[pixel]) for pixel in cover if int(owners[pixel]) != index)
            if other:
                occluder = prepared[other.most_common(1)[0][0]][0]["name"]
        hops = {
            "blend": blend_hop(row),
            "export_deletion": export_deletion_hop(row),
            "bake": bake_hop(row),
            "usdc": usdc_hop(record),
            "spawn": spawn_hop(None if record is None else {"world_min": record["world_min"], "world_max": record["world_max"]}, composed.get(Path(row.get("usd_path") or "x").name)),
            "camera": camera_hop(len(cover), occluded, occluder),
            "rtx_pixels": {"state": "absent", "reason": "not_reached"},
        }
        if hops["camera"]["state"] == "present" and nearest:
            chosen = np.array(sorted(nearest), dtype=np.int64)
            coords = np.column_stack((chosen % width, chosen // width))
            median = np.median(baseline[coords[:, 1], coords[:, 0]], axis=0)
            albedo_array = np.asarray(albedo, dtype=np.float64)
            hops["rtx_pixels"] = rtx_hop(float(np.linalg.norm(median - albedo_array)), float(np.linalg.norm(median - wall_gray)), int(len(nearest)))
            hops["rtx_pixels"]["median_rgb"] = [round(float(value), 2) for value in median]
            hops["rtx_pixels"]["albedo_rgb"] = [round(float(value), 2) for value in albedo_array]
        drop = first_absent(hops)
        traces.append({"name": row["name"], "usd_path": row.get("usd_path") or "", "drop_hop": drop, "group": group_for(drop, row), "hops": hops})

    louver = next(row for row in traces if row["name"] == LOUVER)
    if louver["hops"]["rtx_pixels"]["state"] != "present":
        raise SystemExit(f"reason=louver_color_test_failed hop={louver['drop_hop']}")
    counts = Counter(row["group"] for row in traces)
    oven = next(row for row in traces if row["name"] == OVEN)
    report = {
        "wall_gray_rgb": [round(float(value), 2) for value in wall_gray],
        "composed_mesh_count": len(composed_rows),
        "group_counts": dict(counts),
        "oven_drop_hop": oven["drop_hop"],
        "louver_drop_hop": louver["drop_hop"],
        "meshes": traces,
    }
    TRACE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=oven_drop_trace oven={oven['drop_hop']} louver={louver['drop_hop']} groups={dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
