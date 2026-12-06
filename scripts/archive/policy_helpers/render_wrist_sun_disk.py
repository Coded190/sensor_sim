"""Wrist frame with the four sun texels spread into a 12 degree disk.

The production map ``bundle/textures/world.hdr`` is read and left in place.
The disk is written beside the bundle, and only this process points a scene
at it. The render is the outside hex-nut lens, ``cuda_ad_rgb``, depth 5,
128 samples, seed 1, no denoiser.

    python scripts/policy/render_wrist_sun_disk.py

Call chain:
    pose_snapshot.build_snapshot -> wrist_camera
    mitsuba_step.load_kitchen_scene
    mitsuba_step.apply_snapshot
    envmap filename replaced with world_sun_disk.exr
    mi.set_variant("cuda_ad_rgb")
    mi.load_dict -> mi.render

``mean``, ``p50``, ``p99``, and ``max`` are taken from the per-pixel mean of
the three linear channels. ``top1_energy`` is the sum of that value over the
brightest 1% of pixels, divided by the sum over all pixels. The displayed PNG
scales ``p99`` to 1 and applies the IEC sRGB transfer. The EXR is not scaled.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.policy.envmap_sun_disk import spread_sun_disk

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
DISK_EXR = BUNDLE.parent / "world_sun_disk.exr"
OUT = ROOT / "reports/policy/wrist_view/steps"
ISAAC = ROOT / "reports/policy/wrist_view/isaac_wrist_outside.png"
HDR = BUNDLE / "textures/world.hdr"
SUN_TEXELS = ((88, 345), (88, 346), (89, 345), (89, 346))
RADIUS_DEG = 12.0
SPP = 128
SEED = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_disk() -> dict:
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    raw = np.array(mi.Bitmap(str(HDR))).astype(np.float64)
    bright = np.argpartition(raw[:, :, :3].mean(axis=2).ravel(), -4)[-4:]
    found = sorted((int(index // raw.shape[1]), int(index % raw.shape[1])) for index in bright)
    expected = sorted((int(row), int(col)) for row, col in SUN_TEXELS)
    if found != expected:
        raise SystemExit(f"reason=sun_texels_moved found={found} expected={expected}")
    rows = np.array([row for row, _col in expected])
    cols = np.array([col for _row, col in expected])
    disk, info = spread_sun_disk(raw, RADIUS_DEG, rows, cols)
    DISK_EXR.parent.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(np.ascontiguousarray(disk, dtype=np.float32)).write(str(DISK_EXR))
    info["source_hdr"] = str(HDR)
    info["disk_exr"] = str(DISK_EXR)
    info["source_max"] = float(raw.max())
    info["disk_max"] = float(disk.max())
    print(
        f"event=sun_disk radius_deg={info['radius_deg']:.6g} "
        f"disk_texels={info['disk_texels']} solid_angle_sr={info['disk_solid_angle_sr']:.6g} "
        f"disk_radiance={info['disk_radiance']} source_max={info['source_max']:.6g} "
        f"disk_max={info['disk_max']:.6g} file={DISK_EXR.name}",
        flush=True,
    )
    return info


def _linear_metrics(rgb: np.ndarray) -> dict:
    value = rgb.mean(axis=2)
    order = np.sort(value.ravel())
    top = float(order[int(0.99 * order.size):].sum() / max(float(value.sum()), 1e-12))
    return {
        "mean": float(value.mean()),
        "p50": float(np.percentile(value, 50)),
        "p99": float(np.percentile(value, 99)),
        "max": float(value.max()),
        "top1_energy": top,
        "definition": (
            "mean, p50, p99, and max are statistics of the per-pixel mean of the three "
            "linear channels. top1_energy is the sum of that mean over the brightest 1% "
            "of pixels divided by the sum over all pixels."
        ),
    }


def _encode(linear: np.ndarray, scale: float) -> np.ndarray:
    from sensor_sim.policy.polarization_image import _srgb

    review = _srgb(np.clip(linear * scale, 0.0, None))
    return np.round(np.clip(review, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_review(linear: np.ndarray, metrics: dict) -> Path:
    """Write the p99 review, a median-gray view, and the Isaac comparison.

    The median view scales the per-pixel channel mean so its median is 0.18
    before the sRGB transfer. ``clipped_white`` is the fraction of those
    displayed pixels whose channel mean is above 250. It is not the linear
    ``clipped_white`` used for the Isaac capture.
    """
    p99_scale = 1.0 / metrics["p99"] if metrics["p99"] > 0.0 else 1.0
    median_scale = 0.18 / metrics["p50"] if metrics["p50"] > 0.0 else 1.0
    review = _encode(linear, p99_scale)
    median_view = _encode(linear, median_scale)
    metrics["review_scale"] = p99_scale
    metrics["median_scale"] = median_scale
    metrics["median_clipped_white"] = float(np.mean(median_view.mean(axis=2) > 250.0))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "14_sun_disk_review.png"
    Image.fromarray(review, mode="RGB").save(path)
    Image.fromarray(median_view, mode="RGB").save(OUT / "14_sun_disk_median.png")
    isaac = Image.open(ISAAC).convert("RGB")
    left = isaac.resize((review.shape[1], review.shape[0]))
    sheet = Image.new("RGB", (review.shape[1] * 2, review.shape[0] + 28), (0, 0, 0))
    sheet.paste(left, (0, 28))
    sheet.paste(Image.fromarray(review, mode="RGB"), (review.shape[1], 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "Isaac outside, 8-bit", fill=(255, 255, 255))
    draw.text((review.shape[1] + 8, 6), "Mitsuba disk, p99 sRGB", fill=(255, 255, 255))
    sheet.save(OUT / "14_sun_disk_vs_isaac.png")
    return path


def render() -> None:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    hdr_hash = _sha256(HDR)
    info = _write_disk()
    if _sha256(HDR) != hdr_hash:
        raise SystemExit("reason=world_hdr_changed")
    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    scene["integrator"] = {"type": "path", "max_depth": 5}
    scene["environment"]["filename"] = str(DISK_EXR)
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    mi.set_variant("cuda_ad_rgb")
    loaded = mi.load_dict(scene)
    image = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    rgb = image[:, :, :3].astype(np.float64)
    metrics = _linear_metrics(rgb)
    path = _save_review(rgb, metrics)
    mi.Bitmap(np.ascontiguousarray(rgb, dtype=np.float32)).write(str(OUT / "14_sun_disk.exr"))
    record = {
        "variant": mi.variant(),
        "spp": SPP,
        "seed": SEED,
        "max_depth": 5,
        "denoised": False,
        "film": [int(image.shape[1]), int(image.shape[0])],
        "hdr_sha256": hdr_hash,
        "disk": info,
        "image": metrics,
        "review_png": str(path),
        "compare_png": str(OUT / "14_sun_disk_vs_isaac.png"),
    }
    (OUT / "14_sun_disk_review.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=wrist_sun_disk variant={mi.variant()} spp={SPP} seed={SEED} "
        f"mean={metrics['mean']:.6g} p50={metrics['p50']:.6g} p99={metrics['p99']:.6g} "
        f"max={metrics['max']:.6g} top1_energy={metrics['top1_energy']:.3f} "
        f"file={path.name} denoised=false",
        flush=True,
    )


def main() -> None:
    render()


if __name__ == "__main__":
    main()
