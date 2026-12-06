"""Three wrist-only trials of the blurry close-up. Each trial changes one thing.

    .venv/bin/python scripts/policy/check_wrist_fixes.py

The pose, the 128 samples, the depth, and the review exposure match
``check_wrist_view.py``. ``view_mean`` is the mean of the three displayed
sRGB channels. ``clipped_white`` is the fraction of pixels whose displayed
mean is above 0.98.

* ``albedo`` keeps the perfect aluminum conductor and sets guide pixels whose
  mean albedo is below 1e-3 to 1.
* ``rough`` uses ``roughconductor`` aluminum, GGX, alpha 0.05, and the
  unmodified diffuse-albedo guide.
* ``diffuse`` uses a red diffuse BSDF, reflectance ``[0.8, 0.05, 0.05]``, and
  the unmodified guide.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

BUILD_PYTHON = Path("/home/cmoore/src/mitsuba3/build/python")
ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BUILD_PYTHON))

import numpy as np
from PIL import Image

BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
OUT = ROOT / "reports/policy/wrist_view"
SPP = 128
SEED = 1
RED = [0.8, 0.05, 0.05]

CONDUCTOR = {"type": "conductor", "material": "Al"}
ROUGH = {"type": "roughconductor", "material": "Al", "distribution": "ggx", "alpha": 0.05}
DIFFUSE = {"type": "diffuse", "reflectance": {"type": "rgb", "value": RED}}


def _save(path: Path, image: np.ndarray) -> tuple[float, float]:
    shown = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    array = np.round(shown * 255.0).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path)
    mean = float(shown.mean())
    white = float((shown.mean(axis=2) > 0.98).mean())
    print(
        f"event=wrist_fix path={path.name} shape={array.shape} view_mean={mean:.6g} clipped_white={white:.6g}",
        flush=True,
    )
    return mean, white


def _display(loaded, image: np.ndarray, *, fill_albedo: bool) -> np.ndarray:
    from sensor_sim.policy.mitsuba_step import (
        denoise_stokes_image,
        fill_dark_albedo,
        film_channel_names,
        split_stokes_and_guides,
    )
    from sensor_sim.policy.polarization_image import review_rgb

    stokes, albedo, normals = split_stokes_and_guides(image, film_channel_names(loaded))
    if albedo is None or normals is None:
        raise SystemExit("reason=missing_denoise_guides")
    dark_fraction = 0.0
    if fill_albedo:
        albedo, dark_fraction = fill_dark_albedo(albedo)
    print(f"event=albedo_fill enabled={int(fill_albedo)} dark_fraction={dark_fraction:.6g}", flush=True)
    to_sensor = loaded.sensors()[0].world_transform().inverse()
    denoised = denoise_stokes_image(stokes, albedo=albedo, normals=normals, to_sensor=to_sensor)
    shown, _scale, _p99 = review_rgb(denoised)
    return shown


def _set_t(scene: dict, bsdf: dict) -> None:
    for key in ("dyn_t_stem", "dyn_t_bar"):
        scene[f"grp_{key}"]["mesh"]["bsdf"] = bsdf


def _one(mi, model, name: str, bsdf: dict, *, fill_albedo: bool) -> None:
    import drjit as dr

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot

    print(f"event=wrist_fix_start name={name} fill_albedo={int(fill_albedo)} bsdf={bsdf['type']}", flush=True)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    _set_t(scene, bsdf)
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    loaded = mi.load_dict(scene)
    started = time.perf_counter()
    image = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    elapsed = time.perf_counter() - started
    print(f"event=wrist_fix_render name={name} seconds={elapsed:.4f} spp={SPP}", flush=True)
    _display_image = _display(loaded, image, fill_albedo=fill_albedo)
    _save(OUT / f"wrist_{name}.png", _display_image)
    del loaded, scene, image
    gc.collect()
    dr.flush_malloc_cache()


def main() -> None:
    import mitsuba as mi

    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    mi.set_variant("cuda_ad_spectral_polarized")
    mi.set_log_level(mi.LogLevel.Error)
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    _one(mi, model, "albedo", CONDUCTOR, fill_albedo=True)
    _one(mi, model, "rough", ROUGH, fill_albedo=False)
    _one(mi, model, "diffuse", DIFFUSE, fill_albedo=False)
    print("event=wrist_fix_done", flush=True)


if __name__ == "__main__":
    main()
