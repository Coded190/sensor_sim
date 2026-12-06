"""Apply the dominant-mirror polarization filter to one VisionSIM living-room frame.

The glossy direct and glossy indirect passes share one mirror incident direction
because Cycles does not export a direction per light. That is labeled
``dominant_mirror_direction``. It does not model polarization from earlier bounces.

S3 is identically zero. Emission is zero unless a linear emission EXR is passed
with ``--emission``. Metallic surfaces in this scene are not given the conductor
fit: no per-pixel normal-incidence reflectance is available, and ``specular/color``
is not treated as R0.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import mitsuba as mi
import numpy as np
import torch
from PIL import Image

from sensor_sim.polarization.enfeldt import (
    ANALYZER_RADIANS,
    DEFAULT_IOR,
    S3_IS_ZERO,
    apply_dominant_mirror,
    filter_per_light,
    reconstruction_accepted,
    reconstruction_metrics,
)

mi.set_variant("scalar_rgb")

ANALYZER_DEGREES = (0, 45, 90, 135)


def _load_exr(path: Path) -> np.ndarray:
    bitmap = mi.Bitmap(str(path))
    image = np.array(bitmap, copy=False)
    if image.ndim == 2:
        image = image[..., None]
    image = np.asarray(image[..., :3], dtype=np.float32)
    return image


def _save_exr(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bitmap = mi.Bitmap(np.ascontiguousarray(image[..., :3], dtype=np.float32))
    bitmap.write(str(path))


def _preview(path: Path, image: np.ndarray, *, signed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        scaled = np.zeros(image.shape[:2] + (3,), dtype=np.uint8)
    elif signed:
        limit = float(np.quantile(np.abs(finite), 0.99))
        limit = max(limit, 1e-8)
        rgb = np.clip(image / limit * 0.5 + 0.5, 0.0, 1.0)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=-1)
        scaled = (rgb * 255.0).astype(np.uint8)
    elif image.ndim == 2:
        scale = float(np.quantile(finite, 0.99))
        scale = max(scale, 1e-8)
        gray = np.clip(image / scale, 0.0, 1.0)
        scaled = (np.repeat(gray[..., None], 3, axis=-1) * 255.0).astype(np.uint8)
    else:
        scale = float(np.quantile(finite, 0.99))
        scale = max(scale, 1e-8)
        scaled = (np.clip(image / scale, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(scaled, mode="RGB").save(path)


def _camera(database: Path) -> tuple[np.ndarray, dict]:
    connection = sqlite3.connect(database)
    matrix = json.loads(connection.execute("SELECT transform_matrix FROM _frame").fetchone()[0])
    row = connection.execute("SELECT h, w, fl_x, fl_y, cx, cy FROM _camera").fetchone()
    connection.close()
    c2w = np.asarray(matrix, dtype=np.float64)
    meta = {"height": int(row[0]), "width": int(row[1]), "fl_x": float(row[2]), "fl_y": float(row[3]), "cx": float(row[4]), "cy": float(row[5])}
    return c2w, meta


def _cuda_milliseconds(fn) -> tuple[float, object]:
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    starter.record()
    result = fn()
    ender.record()
    ender.synchronize()
    return float(starter.elapsed_time(ender)), result


def _synthetic_scaling(height: int, width: int, counts: tuple[int, ...]) -> dict[str, float]:
    device = torch.device("cuda")
    timings = {}
    diffuse = torch.zeros((height, width, 3), device=device)
    emission = torch.zeros_like(diffuse)
    view = torch.zeros((height, width, 3), device=device)
    view[..., 2] = 1.0
    reference = torch.zeros_like(view)
    reference[..., 0] = 1.0
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    for count in counts:
        lights = []
        for _ in range(count):
            direction = torch.randn((height, width, 3), generator=generator)
            direction = torch.nn.functional.normalize(direction.to(device), dim=-1)
            glossy = torch.rand((height, width, 3), generator=generator, device="cpu").to(device)
            lights.append((glossy, direction))
        torch.cuda.reset_peak_memory_stats()
        elapsed, _ = _cuda_milliseconds(
            lambda lights=lights: filter_per_light(
                diffuse=diffuse,
                emission=emission,
                glossy_lights=lights,
                view=view,
                camera_reference=reference,
                ior=DEFAULT_IOR,
            )
        )
        timings[f"gpu_ms_{count}_lights"] = elapsed
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--emission", type=Path, default=None)
    args = parser.parse_args()

    root = args.qualification
    frame = "0000/001.exr"
    combined = _load_exr(root / "frames" / frame)
    diffuse_direct = _load_exr(root / "diffuse/direct" / frame)
    diffuse_indirect = _load_exr(root / "diffuse/indirect" / frame)
    diffuse_color = _load_exr(root / "diffuse/color" / frame)
    glossy_direct_raw = _load_exr(root / "specular/direct" / frame)
    glossy_indirect_raw = _load_exr(root / "specular/indirect" / frame)
    glossy_color = _load_exr(root / "specular/color" / frame)
    normal_camera = _load_exr(root / "normals" / frame)
    position_world = _load_exr(root / "points" / frame)
    c2w, camera_meta = _camera(root / "frames/transforms.db")
    shapes = {
        "combined": list(combined.shape),
        "diffuse_direct": list(diffuse_direct.shape),
        "normal": list(normal_camera.shape),
        "points": list(position_world.shape),
    }
    if len({tuple(value) for value in shapes.values()}) != 1:
        raise SystemExit(f"resolution mismatch: {shapes}")
    if tuple(combined.shape[:2]) != (camera_meta["height"], camera_meta["width"]):
        raise SystemExit(f"camera metadata {camera_meta} does not match image {combined.shape}")

    diffuse = (diffuse_direct + diffuse_indirect) * diffuse_color
    glossy_direct = glossy_direct_raw * glossy_color
    glossy_indirect = glossy_indirect_raw * glossy_color
    if args.emission is None:
        emission = np.zeros_like(diffuse)
        emission_note = "E = 0. VisionSIM did not export a linear emission pass. The Infinigen Emit PNG is display-referred and was not used."
    else:
        emission = _load_exr(args.emission)
        emission_note = f"Linear emission EXR {args.emission}."
    reconstruction = diffuse + emission + glossy_direct + glossy_indirect

    device = torch.device("cuda")
    tensors = {
        name: torch.from_numpy(array).to(device)
        for name, array in {
            "diffuse": diffuse,
            "emission": emission,
            "glossy_direct": glossy_direct,
            "glossy_indirect": glossy_indirect,
            "normal": normal_camera,
            "position": position_world,
            "combined": combined,
            "reconstruction": reconstruction,
        }.items()
    }
    c2w_tensor = torch.from_numpy(c2w).to(device=device, dtype=torch.float32)
    finite_position = torch.isfinite(tensors["position"]).all(dim=-1)
    finite_normal = torch.isfinite(tensors["normal"]).all(dim=-1)
    nonzero_normal = torch.linalg.vector_norm(tensors["normal"], dim=-1) > 1e-6
    valid = finite_position & finite_normal & nonzero_normal

    metrics = reconstruction_metrics(tensors["reconstruction"], tensors["combined"], valid)
    accepted = reconstruction_accepted(metrics)
    # Combined still contains emission (ceiling lamp, television) and transmission
    # (window). VisionSIM does not export those passes. The difference is preserved
    # as unpolarized radiance. It is not used to change Omega.
    unseparated = tensors["combined"] - tensors["reconstruction"]
    with_unseparated = tensors["reconstruction"] + unseparated
    unseparated_metrics = reconstruction_metrics(with_unseparated, tensors["combined"], valid)
    survey = json.loads(args.survey.read_text())
    material_assumption = {
        "ior": DEFAULT_IOR,
        "metalness": 0.0,
        "r0": None,
        "reason": (
            "Principled materials are mostly dielectric IOR 1.5. "
            f"{survey.get('metallic_above_0_5')} materials have metalness > 0.5, "
            "but no per-pixel normal-incidence reflectance is available, so the conductor fit is not applied. "
            "specular/color is the glossy color weight, not R0. "
            f"Distinct authored IOR values: {survey.get('distinct_ior')}."
        ),
    }

    report = {
        "approximation": "dominant_mirror_direction",
        "s3": S3_IS_ZERO,
        "emission": emission_note,
        "material_assumption": material_assumption,
        "material_survey": {
            "principled_count": survey.get("principled_count"),
            "metallic_above_0_5": survey.get("metallic_above_0_5"),
            "distinct_ior": survey.get("distinct_ior"),
            "ior_histogram": survey.get("ior_histogram"),
            "other_bsdf": survey.get("other_bsdf"),
            "multi_bsdf_or_glass_materials": survey.get("multi_bsdf_or_glass_materials"),
        },
        "camera": camera_meta,
        "normal_convention": "N_world = normalize(R_c2w.T @ N_exr). R_c2w @ N_exr faced away on 57% of valid pixels.",
        "c2w": c2w.tolist(),
        "reconstruction_diffuse_glossy": metrics,
        "reconstruction_accepted": accepted,
        "reconstruction_with_unseparated": unseparated_metrics,
        "unseparated_contribution": (
            "combined - (diffuse + glossy). Positive values are emission and transmission "
            "visible on the ceiling lamp, the television, and the window. Negative values "
            "are per-pass denoising disagreement. This term stays unpolarized."
        ),
        "reconstruction_definitions": {
            "mean_absolute_error": "mean of |reconstruction - combined| over valid pixels and RGB samples",
            "maximum_absolute_error": "max of that absolute residual",
            "relative_rmse": "sqrt(mean(residual^2)) / sqrt(mean(combined^2))",
            "relative_rmse_luma": "same ratio on Rec.709 luma 0.2126 R + 0.7152 G + 0.0722 B",
            "acceptance": "relative luma RMSE <= 0.05 and |signed mean luma residual| <= 0.02 * |mean combined luma|",
        },
        "unmodeled": [
            "per-light incident directions",
            "polarization carried through previous bounces",
            "transmission and refraction",
            "circular polarization",
            "conductor polarization on the nine metallic materials, because R0 is unavailable",
        ],
    }
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    end_to_end_start = time.perf_counter()
    gpu_ms, result = _cuda_milliseconds(
        lambda: apply_dominant_mirror(
            diffuse=tensors["diffuse"],
            emission=tensors["emission"] + unseparated,
            glossy_direct=tensors["glossy_direct"],
            glossy_indirect=tensors["glossy_indirect"],
            normal_camera=tensors["normal"],
            position_world=tensors["position"],
            c2w=c2w_tensor,
            ior=DEFAULT_IOR,
            metalness=0.0,
            valid=valid,
        )
    )
    torch.cuda.synchronize()
    scene_allocated = int(torch.cuda.max_memory_allocated())
    scene_reserved = int(torch.cuda.max_memory_reserved())
    negative = float(result["negative_facing_fraction"].item())
    report["negative_facing_fraction"] = negative
    report["negative_facing_definition"] = "share of valid pixels with dot(N_world, V_world) <= 0"
    if negative > 0.5:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        raise SystemExit(f"Facing-normal fraction failed: {negative:.3f} of valid pixels have dot(N, V) <= 0.")

    arrays = {key: result[key].detach().float().cpu().numpy() for key in ("beauty", "s0", "s1", "s2", "dolp", "dolp_clamped", "aolp")}
    normalized = result["normalized"].detach().float().cpu().numpy()
    physical = result["physical"].detach().float().cpu().numpy()
    if not np.isfinite(normalized).all() or not np.isfinite(physical).all() or not all(np.isfinite(value).all() for value in arrays.values()):
        raise SystemExit("Polarization outputs contain NaN or infinity.")

    out = args.output
    _save_exr(out / "beauty.exr", arrays["beauty"])
    _preview(out / "previews/beauty.png", arrays["beauty"])
    for index, degrees in enumerate(ANALYZER_DEGREES):
        _save_exr(out / f"normalized/{degrees}.exr", normalized[index])
        _save_exr(out / f"physical/{degrees}.exr", physical[index])
        _preview(out / f"previews/normalized_{degrees}.png", normalized[index])
        _preview(out / f"previews/physical_{degrees}.png", physical[index])
    for name in ("s0", "s1", "s2"):
        _save_exr(out / f"stokes/{name}.exr", arrays[name])
        _preview(out / f"previews/{name}.png", arrays[name], signed=name != "s0")
    _save_exr(out / "dolp.exr", np.repeat(arrays["dolp_clamped"][..., None], 3, axis=-1))
    _save_exr(out / "dolp_unclamped.exr", np.repeat(arrays["dolp"][..., None], 3, axis=-1))
    aolp_rgb = np.repeat(arrays["aolp"][..., None], 3, axis=-1)
    _save_exr(out / "aolp.exr", aolp_rgb)
    _preview(out / "previews/dolp.png", arrays["dolp_clamped"])
    _preview(out / "previews/aolp.png", arrays["aolp"], signed=True)
    _save_exr(out / "diagnostics/unseparated.exr", unseparated.detach().float().cpu().numpy())
    _preview(out / "previews/unseparated.png", unseparated.detach().float().cpu().numpy(), signed=True)
    _save_exr(out / "diagnostics/glossy_direct.exr", glossy_direct)
    _save_exr(out / "diagnostics/glossy_indirect.exr", glossy_indirect)
    _preview(out / "previews/glossy_direct.png", glossy_direct)
    _preview(out / "previews/glossy_indirect.png", glossy_indirect)

    end_to_end_ms = (time.perf_counter() - end_to_end_start) * 1000.0
    scaling = _synthetic_scaling(combined.shape[0], combined.shape[1], (1, 8))
    report["performance"] = {
        "gpu_filter_ms": gpu_ms,
        "end_to_end_postprocess_ms": end_to_end_ms,
        "peak_allocated_bytes": scene_allocated,
        "peak_reserved_bytes": scene_reserved,
        "timing_method": "torch.cuda.Event elapsed_time after synchronize",
        "extra_full_resolution_buffers": [
            "beauty",
            "normalized x4",
            "physical x4",
            "omega x4",
            "s0",
            "s1",
            "s2",
            "dolp",
            "dolp_clamped",
            "aolp",
            "psi",
            "valid",
            "camera_x",
            "view",
            "normal_world",
        ],
        "extra_full_resolution_buffer_count": 24,
        "synthetic_light_scaling": scaling,
        "cycles_note": "The Cycles sample time is a render cost, not a real-time frame rate.",
    }
    report["analyzers_rad"] = list(ANALYZER_RADIANS)
    report["aolp"] = "0.5 * atan2(S2_luma, S1_luma) in radians, range (-pi/2, pi/2]"
    report["scalar_projection"] = "Rec.709 luma of S0, S1, and S2 before DoLP and AoLP"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"reconstruction_accepted": accepted, "negative_facing_fraction": negative, "gpu_filter_ms": gpu_ms, "relative_rmse_luma": metrics["relative_rmse_luma"]}, indent=2))


if __name__ == "__main__":
    main()
