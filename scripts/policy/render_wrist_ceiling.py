"""Wrist frames with one added ceiling panel. The kitchen files stay put.

The panel is a Mitsuba rectangle, 0.8 m by 0.8 m, radiance 200 on each
channel. Its normal is world -Z. Power is ``pi * radiance * area`` for a
Lambertian area emitter: ``pi * 200 * 0.64 = 402.1 W``. It sits 0.8 m along
the wrist's horizontal look from the lens, at z = 2.20 m, over the counter
the camera faces. The two existing 69 W spheres are left on.

``with_env`` keeps ``textures/world.hdr``. ``no_env`` removes that emitter
so the panel is the only new source against the unchanged kitchen. Both are
``cuda_ad_rgb``, path depth 5, 128 samples, seed 1, no denoiser, no graph
reuse. The arm stays the gray cubes so this can be compared with frame 07.

    python scripts/policy/render_wrist_ceiling.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
OUT = ROOT / "reports/policy/wrist_view/steps/ceiling"
ISAAC = ROOT / "reports/policy/wrist_view/isaac_wrist_outside.png"
PRIOR = ROOT / "reports/policy/wrist_view/steps/07_outside_rgb_review.png"
SPP = 128
SEED = 1
DEPTH = 5
PANEL_RADIANCE = 200.0
PANEL_HALF_M = 0.4


def _metrics(rgb: np.ndarray) -> dict:
    value = rgb[:, :, :3].mean(axis=2)
    finite = np.isfinite(value)
    data = value[finite]
    order = np.sort(data)
    total = float(data.sum()) if data.size else 0.0
    return {
        "nan_fraction": float(1.0 - finite.mean()),
        "mean": float(data.mean()) if data.size else float("nan"),
        "p50": float(np.percentile(data, 50)) if data.size else float("nan"),
        "p99": float(np.percentile(data, 99)) if data.size else float("nan"),
        "max": float(data.max()) if data.size else float("nan"),
        "top1_energy": float(order[int(0.99 * order.size):].sum() / max(total, 1e-12)) if data.size else float("nan"),
    }


def _review(rgb: np.ndarray) -> np.ndarray:
    from sensor_sim.policy.polarization_image import _srgb

    value = np.nan_to_num(rgb[:, :, :3].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p99 = float(np.percentile(value.mean(axis=2), 99))
    scale = 1.0 / p99 if p99 > 0.0 else 1.0
    shown = _srgb(np.clip(value * scale, 0.0, None))
    return np.round(np.clip(shown, 0.0, 1.0) * 255.0).astype(np.uint8)


def _panel(origin: np.ndarray, forward: np.ndarray) -> tuple[dict, dict]:
    import mitsuba as mi

    horizontal = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
    horizontal /= np.linalg.norm(horizontal)
    center = origin + 0.8 * horizontal
    center[2] = 2.20
    # Mitsuba look_at maps local +Z to (target - origin). The rectangle emits
    # along +Z, so the target is below the panel.
    below = center + np.array([0.0, 0.0, -1.0])
    to_world = mi.ScalarTransform4f.look_at(origin=center.tolist(), target=below.tolist(), up=[0.0, 1.0, 0.0])
    to_world = to_world @ mi.ScalarTransform4f.scale([PANEL_HALF_M, PANEL_HALF_M, 1.0])
    area = 4.0 * PANEL_HALF_M * PANEL_HALF_M
    power = float(np.pi * PANEL_RADIANCE * area)
    toward = center - origin
    toward = toward / np.linalg.norm(toward)
    angle = float(np.degrees(np.arccos(np.clip(float(np.dot(toward, forward)), -1.0, 1.0))))
    shape = {
        "type": "rectangle",
        "to_world": to_world,
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [PANEL_RADIANCE, PANEL_RADIANCE, PANEL_RADIANCE]}},
    }
    info = {
        "center_m": [float(v) for v in center],
        "size_m": [0.8, 0.8],
        "normal": [0.0, 0.0, -1.0],
        "radiance": PANEL_RADIANCE,
        "area_m2": area,
        "power_w": power,
        "power_definition": "pi * radiance * area, Lambertian area emitter",
        "angle_from_wrist_axis_deg": angle,
    }
    return shape, info


def _load(keep_env: bool):
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    scene["integrator"] = {"type": "path", "max_depth": DEPTH}
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    mi.set_variant("cuda_ad_rgb")
    wrist = snapshot["wrist_camera"]
    origin = np.asarray(wrist["origin_m"], dtype=np.float64)
    forward = np.asarray(wrist["target_m"], dtype=np.float64) - origin
    forward = forward / np.linalg.norm(forward)
    scene["ceiling_panel"], info = _panel(origin, forward)
    if not keep_env:
        scene.pop("environment", None)
    if mi.variant() != "cuda_ad_rgb":
        raise SystemExit(f"reason=variant variant={mi.variant()}")
    return mi, mi.load_dict(scene), info


def _render(label: str, keep_env: bool) -> dict:
    mi, loaded, info = _load(keep_env)
    image = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    rgb = image[:, :, :3].astype(np.float64)
    metrics = _metrics(rgb)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"wrist_{label}.png"
    Image.fromarray(_review(rgb), mode="RGB").save(path)
    print(
        f"event=ceiling_wrist label={label} nan={metrics['nan_fraction']:.6g} mean={metrics['mean']:.6g} p50={metrics['p50']:.6g} "
        f"p99={metrics['p99']:.6g} max={metrics['max']:.6g} top1_energy={metrics['top1_energy']:.3f} "
        f"file={path.name}",
        flush=True,
    )
    return {"label": label, "keep_env": keep_env, "panel": info, "image": metrics, "png": str(path)}


def _sheet() -> None:
    paths = [
        ("Isaac outside", ISAAC),
        ("no panel, env", PRIOR),
        ("panel + env", OUT / "wrist_with_env.png"),
        ("panel, env off", OUT / "wrist_no_env.png"),
    ]
    width, height, label = 384, 216, 22
    sheet = Image.new("RGB", (width * len(paths), height + label), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for index, (title, path) in enumerate(paths):
        image = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        sheet.paste(image, (index * width, label))
        draw.text((index * width + 6, 4), title, fill=(255, 255, 255))
    sheet.save(OUT / "sheet.png")


def main() -> None:
    with_env = _render("with_env", True)
    no_env = _render("no_env", False)
    _sheet()
    record = {
        "variant": "cuda_ad_rgb",
        "integrator": "path",
        "max_depth": DEPTH,
        "spp": SPP,
        "seed": SEED,
        "denoiser": False,
        "reuse_graph": False,
        "arm": "gray 4 cm cubes",
        "t_bsdf": "conductor Al",
        "environment": "textures/world.hdr when keep_env is true",
        "definition": "mean, p50, p99, and max are the per-pixel mean of the three linear channels. top1_energy is the brightest 1% of those pixels divided by the sum of all pixels.",
        "with_env": with_env,
        "no_env": no_env,
    }
    (OUT / "ceiling.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"event=ceiling_sheet path={OUT / 'sheet.png'}", flush=True)


if __name__ == "__main__":
    main()
