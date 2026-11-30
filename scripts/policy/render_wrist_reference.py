"""Render the outside wrist pose in Mitsuba, without the denoiser.

``rgb`` is a depth-5 path in ``cuda_ad_rgb``. ``spectral`` is the production
Stokes integrator in ``cuda_ad_spectral_polarized``, and the picture is raw
S0. Both use the hex-nut lens from ``pose_snapshot.wrist_camera``, 128
samples, and the same 99th-percentile sRGB scale.

    python scripts/policy/render_wrist_reference.py rgb
    python scripts/policy/render_wrist_reference.py spectral

``rgb_p99`` and ``s0_p99`` are the 99th percentile of the per-pixel mean of
the three linear channels. ``view_mean`` is the mean of the displayed sRGB
image.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
OUT = ROOT / "reports/policy/wrist_view/steps"
SPP = 128
SEED = 1


def _save(shown: np.ndarray, name: str) -> Path:
    array = np.round(np.clip(shown, 0.0, 1.0) * 255.0).astype(np.uint8)
    path = OUT / name
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)
    return path


def _scene():
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    return mi, scene


def render_rgb() -> None:
    from sensor_sim.policy.polarization_image import _srgb

    mi, scene = _scene()
    scene["integrator"] = {"type": "path", "max_depth": 5}
    mi.set_variant("cuda_ad_rgb")
    loaded = mi.load_dict(scene)
    image = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    rgb = image[:, :, :3].astype(np.float64)
    p99 = float(np.percentile(rgb.mean(axis=2), 99))
    scale = 1.0 / p99 if p99 > 0.0 else 1.0
    shown = _srgb(np.clip(rgb * scale, 0.0, None))
    path = _save(shown, "07_outside_rgb_review.png")
    print(
        f"event=wrist_reference variant={mi.variant()} path={path.name} spp={SPP} "
        f"rgb_mean={float(rgb.mean()):.6g} rgb_p99={p99:.6g} scale={scale:.6g} "
        f"view_mean={float(shown.mean()):.6g} denoised=false",
        flush=True,
    )


def render_spectral() -> None:
    from sensor_sim.policy.mitsuba_step import film_channel_names, split_stokes_and_guides
    from sensor_sim.policy.polarization_image import review_rgb

    mi, scene = _scene()
    loaded = mi.load_dict(scene)
    image = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    stokes, _albedo, _normals = split_stokes_and_guides(image, film_channel_names(loaded))
    shown, scale, p99 = review_rgb(stokes)
    path = _save(shown, "08_outside_s0_review.png")
    print(
        f"event=wrist_reference variant={mi.variant()} path={path.name} spp={SPP} "
        f"s0_p99={p99:.6g} scale={scale:.6g} view_mean={float(shown.mean()):.6g} denoised=false",
        flush=True,
    )


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice == "rgb":
        render_rgb()
    elif choice == "spectral":
        render_spectral()
    else:
        raise SystemExit("usage: render_wrist_reference.py rgb|spectral")


if __name__ == "__main__":
    main()
