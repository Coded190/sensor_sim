"""Check the wrist aim, then time one depth-5 replay.

The source build has to come before the installed wheel:

    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:$PYTHONPATH \
        .venv/bin/python scripts/policy/check_wrist_view.py

``view_mean`` is the arithmetic mean of the three displayed sRGB channels.
The display denoises RGB and S0 with the albedo and shading-normal guides,
then scales S0 so the 99th percentile of the per-pixel S0 mean is 1 and
applies the sRGB transfer. The PNG is 256 by 256, the film size.

``graph_record_seconds`` is the wall clock of the first 128-sample ``mi.render``
through the NumPy copy. ``graph_replay_seconds`` is the next call at the same
film size, sample count, and seed. The integrator depth is the value already
in the kitchen dict. This script does not set ``max_depth``.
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
OUT = ROOT / "reports/policy/wrist_view"
SPP = 128
SEED = 1


def _attach_log(mi, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    mi.logger().add_appender(mi.StreamAppender(str(path)))


def _save(path: Path, image: np.ndarray) -> float:
    shown = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    array = np.round(shown * 255.0).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path)
    mean = float(shown.mean())
    white = float((shown.mean(axis=2) > 0.98).mean())
    print(
        f"event=wrist_view path={path} shape={array.shape} view_mean={mean:.6g} clipped_white={white:.6g}",
        flush=True,
    )
    return mean


def _render(mi, loaded, spp: int) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    image = np.array(mi.render(loaded, spp=spp, seed=SEED))
    return image, time.perf_counter() - started


def _display(loaded, image: np.ndarray) -> np.ndarray:
    from sensor_sim.policy.mitsuba_step import denoise_wrist_render
    from sensor_sim.policy.polarization_image import review_rgb

    shown, _scale, _p99 = review_rgb(denoise_wrist_render(loaded, image))
    return shown


def main() -> None:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import (
        _hidden_cube,
        _occludes_wrist,
        load_kitchen_scene,
    )
    from sensor_sim.policy.pose_snapshot import (
        INITIAL_JOINTS,
        ROOM_FORWARD,
        ROOM_ORIGIN_M,
        ROOM_UP,
        build_snapshot,
    )
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    mi.set_log_level(mi.LogLevel.Info)
    OUT.mkdir(parents=True, exist_ok=True)
    _attach_log(mi, OUT / "wrist_view.log")
    print(f"event=graph_build module={mi.__file__}", flush=True)

    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    nested = scene["integrator"]["integrator"]
    path = nested["path"] if nested.get("type") == "aov" else nested
    depth = int(path["max_depth"])
    print(f"event=integrator max_depth={depth}", flush=True)
    if depth != 5:
        raise SystemExit(f"reason=depth_not_production max_depth={depth}")

    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    from sensor_sim.policy.mitsuba_step import apply_snapshot

    apply_snapshot(scene, snapshot)
    wrist = snapshot["wrist_camera"]
    origin = np.asarray(wrist["origin_m"], dtype=np.float64)
    target = np.asarray(wrist["target_m"], dtype=np.float64)
    forward = target - origin
    forward = forward / np.linalg.norm(forward)
    t_origin = np.asarray(snapshot["t_matrix"], dtype=np.float64)[:3, 3]
    toward_t = t_origin - origin
    distance = float(np.linalg.norm(toward_t))
    cosine = float(np.dot(forward, toward_t / distance))
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    print(
        "event=wrist_aim "
        f"origin={origin.round(4).tolist()} approach={forward.round(4).tolist()} "
        f"distance_to_t_m={distance:.4f} angle_deg={angle:.3f}",
        flush=True,
    )
    hidden = [
        name
        for name, rows in snapshot["link_matrices"].items()
        if _occludes_wrist(rows, origin, forward)
    ]
    print(f"event=wrist_hidden links={','.join(hidden) if hidden else 'none'}", flush=True)

    loaded = mi.load_dict(scene)
    log_path = OUT / "wrist_view.log"
    before = log_path.read_text(encoding="utf-8", errors="replace")
    first, record_seconds = _render(mi, loaded, SPP)
    recorded = log_path.read_text(encoding="utf-8", errors="replace")
    fresh = recorded[len(before):]
    if "event=graph_record" not in fresh or "Computation graph recorded" not in fresh:
        raise SystemExit("reason=missing_graph_record")
    replay, replay_seconds = _render(mi, loaded, SPP)
    after = log_path.read_text(encoding="utf-8", errors="replace")
    replay_log = after[len(recorded):]
    if "event=graph_replay" not in replay_log or "Computation graph recorded" in replay_log:
        raise SystemExit("reason=missing_graph_replay")
    unchanged = float(np.max(np.abs(first - replay)))
    print(
        f"event=depth5_timing spp={SPP} graph_record_seconds={record_seconds:.4f} "
        f"graph_replay_seconds={replay_seconds:.4f} unchanged_max_abs={unchanged:.6g}",
        flush=True,
    )
    wrist_mean = _save(OUT / "wrist.png", _display(loaded, replay))

    params = mi.traverse(loaded)
    hidden_matrix = mi.Transform4f(_hidden_cube())
    parked = []
    for key in list(params.keys()):
        if key.startswith("dyn_") and key.endswith(".to_world") and not key.startswith("dyn_t_"):
            params[key] = hidden_matrix
            parked.append(key)
    params.update()
    print(f"event=wrist_arm_parked count={len(parked)}", flush=True)
    parked_image, _seconds = _render(mi, loaded, SPP)
    parked_mean = _save(OUT / "wrist_arm_parked.png", _display(loaded, parked_image))

    room_origin = np.asarray(ROOM_ORIGIN_M, dtype=np.float64)
    room_forward = np.asarray(ROOM_FORWARD, dtype=np.float64)
    room_forward = room_forward / np.linalg.norm(room_forward)
    room_target = room_origin + room_forward
    params["sensor.to_world"] = mi.Transform4f.look_at(
        origin=room_origin.tolist(),
        target=room_target.tolist(),
        up=list(ROOM_UP),
    )
    params.update()
    room_image, _seconds = _render(mi, loaded, SPP)
    room_mean = _save(OUT / "room.png", _display(loaded, room_image))
    print(
        "event=wrist_view_means "
        f"wrist={wrist_mean:.6g} arm_parked={parked_mean:.6g} room={room_mean:.6g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
