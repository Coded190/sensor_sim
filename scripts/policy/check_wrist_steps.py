"""Save each wrist capture step and compare the recorded render with its replay.

    .venv/bin/python scripts/policy/check_wrist_steps.py

``replay_max_abs`` is the maximum absolute difference of the linear film
between the first render and the next one at the same pose, sample count, and
seed. ``moved_s0_mean_abs`` is the mean absolute difference of linear S0 after
the sensor origin moves 5 cm along +X. ``view_mean`` is the mean of the three
displayed sRGB channels.
"""

from __future__ import annotations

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
OUT = ROOT / "reports/policy/wrist_view/steps"
SPP = 128
SEED = 1


def _save(path: Path, image: np.ndarray) -> float:
    shown = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    array = np.round(shown * 255.0).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path)
    mean = float(shown.mean())
    white = float((shown.mean(axis=2) > 0.98).mean())
    print(f"event=wrist_step path={path.name} view_mean={mean:.6g} clipped_white={white:.6g}", flush=True)
    return mean


def _s0(stokes: np.ndarray) -> np.ndarray:
    from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES

    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    return np.stack([stokes[:, :, index[f"S0.{band}"]] for band in "RGB"], axis=-1)


def main() -> None:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import (
        apply_snapshot,
        denoise_stokes_image,
        film_channel_names,
        load_kitchen_scene,
        split_stokes_and_guides,
    )
    from sensor_sim.policy.polarization_image import review_rgb, wrist_rgb
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    mi.set_variant("cuda_ad_spectral_polarized")
    mi.set_log_level(mi.LogLevel.Error)
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    loaded = mi.load_dict(scene)
    started = time.perf_counter()
    recorded = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    record_seconds = time.perf_counter() - started
    started = time.perf_counter()
    replayed = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    replay_seconds = time.perf_counter() - started
    delta = float(np.max(np.abs(recorded.astype(np.float64) - replayed.astype(np.float64))))
    print(
        f"event=wrist_step_replay record_seconds={record_seconds:.4f} "
        f"replay_seconds={replay_seconds:.4f} replay_max_abs={delta:.6g}",
        flush=True,
    )
    names = film_channel_names(loaded)
    stokes, albedo, normals = split_stokes_and_guides(recorded, names)
    raw_s0 = _s0(stokes)
    print(
        f"event=wrist_step_raw s0_mean={float(raw_s0.mean()):.6g} "
        f"s0_p99={float(np.percentile(raw_s0.mean(axis=2), 99)):.6g} "
        f"albedo_mean={float(albedo.mean()):.6g}",
        flush=True,
    )
    _save(OUT / "01_raw_s0_review.png", review_rgb(stokes)[0])
    _save(OUT / "02_raw_s0_stops3.png", wrist_rgb(stokes))
    to_sensor = loaded.sensors()[0].world_transform().inverse()
    denoised = denoise_stokes_image(stokes, albedo=albedo, normals=normals, to_sensor=to_sensor)
    _save(OUT / "03_denoised_review.png", review_rgb(denoised)[0])
    _save(OUT / "04_denoised_stops3.png", wrist_rgb(denoised))

    params = mi.traverse(loaded)
    origin = np.asarray(snapshot["wrist_camera"]["origin_m"], dtype=np.float64)
    target = np.asarray(snapshot["wrist_camera"]["target_m"], dtype=np.float64)
    origin[0] += 0.05
    target[0] += 0.05
    params["sensor.to_world"] = mi.Transform4f.look_at(
        origin=origin.tolist(),
        target=target.tolist(),
        up=list(snapshot["wrist_camera"]["up"]),
    )
    params.update()
    moved = np.array(mi.render(loaded, spp=SPP, seed=SEED))
    moved_stokes, _albedo, _normals = split_stokes_and_guides(moved, names)
    moved_delta = float(np.mean(np.abs(_s0(moved_stokes).astype(np.float64) - raw_s0.astype(np.float64))))
    print(f"event=wrist_step_moved moved_s0_mean_abs={moved_delta:.6g}", flush=True)
    _save(OUT / "05_moved_5cm_review.png", review_rgb(denoise_stokes_image(moved_stokes, albedo=_albedo, normals=_normals, to_sensor=loaded.sensors()[0].world_transform().inverse()))[0])


if __name__ == "__main__":
    main()
