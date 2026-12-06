"""One wrist frame from stock Mitsuba, next to the frozen-graph replay.

Stock means ``reuse_graph`` is absent. DrJit records the computation graph
for that render and launches it once. The log line is ``Computation graph
recorded`` and there is no ``event=graph_replay``.

Replay means the source-build integrator flag ``reuse_graph`` is set. The
first ``mi.render`` freezes the graph (``event=graph_record``). The second
call with the same film, sample count, and seed replays it
(``event=graph_replay``) and must not record another graph.

Both use the original ``textures/world.hdr``, the aluminum T, the hex-nut
lens, depth 5, 128 samples, and seed 1. There is no denoiser and no sun
disk. The room row uses the Infinigen room pose and a 15 mm lens. Its film
is 640x360, half of the 1280x720 Isaac room frame, so the wavefront stays
near the wrist render.

    python scripts/policy/compare_graph_walk.py

``mean``, ``p50``, ``p99``, and ``max`` are the per-pixel mean of the three
linear channels. ``top1_energy`` is the brightest 1% of those pixels divided
by the sum of all pixels. ``walk_replay_max_abs`` is the max absolute
difference of the linear arrays, replay minus stock walk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
VIEW = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_view.json"
OUT = ROOT / "reports/policy/wrist_view/steps/graph_walk"
ISAAC_WRIST = ROOT / "reports/policy/wrist_view/isaac_wrist_outside.png"
ISAAC_ROOM = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/isaac/rgb_with_robot.png"
HDR = BUNDLE / "textures/world.hdr"
SPP = 128
SEED = 1
DEPTH = 5
ROOM_WIDTH = 640
ROOM_HEIGHT = 360


def _metrics(rgb: np.ndarray) -> dict:
    value = rgb[:, :, :3].mean(axis=2)
    order = np.sort(value.ravel())
    top = float(order[int(0.99 * order.size):].sum() / max(float(value.sum()), 1e-12))
    return {
        "mean": float(value.mean()),
        "p50": float(np.percentile(value, 50)),
        "p99": float(np.percentile(value, 99)),
        "max": float(value.max()),
        "top1_energy": top,
    }


def _review(rgb: np.ndarray) -> np.ndarray:
    from sensor_sim.policy.polarization_image import _srgb

    value = rgb[:, :, :3].astype(np.float64)
    p99 = float(np.percentile(value.mean(axis=2), 99))
    scale = 1.0 / p99 if p99 > 0.0 else 1.0
    shown = _srgb(np.clip(value * scale, 0.0, None))
    return np.round(np.clip(shown, 0.0, 1.0) * 255.0).astype(np.uint8)


def _diff_view(walk: np.ndarray, replay: np.ndarray) -> np.ndarray:
    from sensor_sim.policy.polarization_image import _srgb

    delta = np.abs(walk[:, :, :3] - replay[:, :, :3]).mean(axis=2)
    p99 = float(np.percentile(delta, 99))
    scale = 1.0 / p99 if p99 > 0.0 else 1.0
    gray = _srgb(np.clip(delta * scale, 0.0, None))
    rgb = np.stack([gray, gray, gray], axis=-1)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _room_sensor() -> dict:
    import mitsuba as mi

    camera = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
    origin = np.asarray(camera["origin_m"], dtype=np.float64)
    forward = np.asarray(camera["forward"], dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    fov = float(np.degrees(2.0 * np.arctan((float(camera["sensor_width_mm"]) / 2.0) / float(camera["lens_mm"]))))
    return {
        "type": "perspective",
        "fov": fov,
        "fov_axis": "x",
        "to_world": mi.ScalarTransform4f.look_at(
            origin=origin.tolist(),
            target=(origin + forward).tolist(),
            up=list(camera["up"]),
        ),
        "sampler": {"type": "independent"},
        "film": {
            "type": "hdrfilm",
            "width": ROOM_WIDTH,
            "height": ROOM_HEIGHT,
            "pixel_format": "rgb",
            "rfilter": {"type": "box"},
        },
    }


def _load(reuse: bool, camera: str):
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    scene["integrator"] = {"type": "path", "max_depth": DEPTH}
    if reuse:
        scene["integrator"]["reuse_graph"] = True
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    mi.set_variant("cuda_ad_rgb")
    if camera == "room":
        scene["sensor"] = _room_sensor()
    if scene["environment"].get("filename") != str(HDR.resolve()) and not str(scene["environment"].get("filename", "")).endswith("textures/world.hdr"):
        raise SystemExit(f"reason=envmap_not_original file={scene['environment'].get('filename')}")
    print(
        f"event=graph_config camera={camera} reuse_graph={int(reuse)} variant_before_load={mi.variant()} "
        f"integrator=path max_depth={DEPTH} spp={SPP} seed={SEED} denoise=0 "
        f"env={scene['environment']['filename']}",
        flush=True,
    )
    loaded = mi.load_dict(scene)
    if mi.variant() != "cuda_ad_rgb":
        raise SystemExit(f"reason=variant variant={mi.variant()}")
    return mi, loaded


def _render_pair(camera: str) -> dict:
    import mitsuba as mi

    mi.set_log_level(mi.LogLevel.Info)
    log_path = OUT / f"{camera}.log"
    OUT.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    mi.logger().add_appender(mi.StreamAppender(str(log_path)))

    mi, walk_scene = _load(False, camera)
    walk = np.array(mi.render(walk_scene, spp=SPP, seed=SEED))
    del walk_scene
    walk_log = log_path.read_text(encoding="utf-8", errors="replace")
    if "event=graph_replay" in walk_log or "event=reuse_graph_ctor" in walk_log:
        raise SystemExit(f"reason=walk_used_reuse camera={camera}")
    if "Computation graph recorded" not in walk_log:
        raise SystemExit(f"reason=walk_did_not_trace camera={camera}")

    _mi, reuse_scene = _load(True, camera)
    recorded_at = len(log_path.read_text(encoding="utf-8", errors="replace"))
    record = np.array(mi.render(reuse_scene, spp=SPP, seed=SEED))
    after_record = log_path.read_text(encoding="utf-8", errors="replace")
    record_log = after_record[recorded_at:]
    if "event=graph_record" not in record_log or "Computation graph recorded" not in record_log:
        raise SystemExit(f"reason=missing_graph_record camera={camera}")
    replayed_at = len(after_record)
    replay = np.array(mi.render(reuse_scene, spp=SPP, seed=SEED))
    replay_log = log_path.read_text(encoding="utf-8", errors="replace")[replayed_at:]
    if "event=graph_replay" not in replay_log or "Computation graph recorded" in replay_log:
        raise SystemExit(f"reason=missing_graph_replay camera={camera}")
    del reuse_scene

    walk_rgb = walk[:, :, :3].astype(np.float64)
    replay_rgb = replay[:, :, :3].astype(np.float64)
    record_rgb = record[:, :, :3].astype(np.float64)
    result = {
        "camera": camera,
        "film": [int(walk.shape[1]), int(walk.shape[0])],
        "walk": _metrics(walk_rgb),
        "reuse_record": _metrics(record_rgb),
        "reuse_replay": _metrics(replay_rgb),
        "record_replay_max_abs": float(np.max(np.abs(record_rgb - replay_rgb))),
        "walk_replay_max_abs": float(np.max(np.abs(walk_rgb - replay_rgb))),
        "walk_replay_mean_abs": float(np.mean(np.abs(walk_rgb - replay_rgb))),
    }
    Image.fromarray(_review(walk_rgb), mode="RGB").save(OUT / f"{camera}_walk.png")
    Image.fromarray(_review(replay_rgb), mode="RGB").save(OUT / f"{camera}_reuse.png")
    Image.fromarray(_diff_view(walk_rgb, replay_rgb), mode="RGB").save(OUT / f"{camera}_diff.png")
    print(
        f"event=graph_compare camera={camera} film={result['film'][0]}x{result['film'][1]} "
        f"walk_mean={result['walk']['mean']:.6g} walk_p50={result['walk']['p50']:.6g} "
        f"walk_p99={result['walk']['p99']:.6g} walk_max={result['walk']['max']:.6g} "
        f"walk_top1={result['walk']['top1_energy']:.3f} "
        f"replay_mean={result['reuse_replay']['mean']:.6g} replay_max={result['reuse_replay']['max']:.6g} "
        f"walk_replay_max_abs={result['walk_replay_max_abs']:.6g} "
        f"record_replay_max_abs={result['record_replay_max_abs']:.6g}",
        flush=True,
    )
    return result


def _fit(path: Path, width: int, height: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return image.resize((width, height), Image.Resampling.BILINEAR)


def _sheet(wrist: dict, room: dict) -> None:
    columns = [
        ("Isaac", ISAAC_WRIST, ISAAC_ROOM),
        ("Mitsuba walk", OUT / "wrist_walk.png", OUT / "room_walk.png"),
        ("Mitsuba reuse", OUT / "wrist_reuse.png", OUT / "room_reuse.png"),
        ("|walk-reuse|", OUT / "wrist_diff.png", OUT / "room_diff.png"),
    ]
    width, height = 480, 270
    label = 22
    sheet = Image.new("RGB", (width * len(columns), (height + label) * 2), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    rows = (
        (0, "wrist", columns[0][1], columns[1][1], columns[2][1], columns[3][1]),
        (1, "room", columns[0][2], columns[1][2], columns[2][2], columns[3][2]),
    )
    for row, _name, *paths in rows:
        for column, path in enumerate(paths):
            sheet.paste(_fit(path, width, height), (column * width, row * (height + label) + label))
            draw.text((column * width + 6, row * (height + label) + 4), columns[column][0], fill=(255, 255, 255))
    draw.text((6, 4), "wrist", fill=(255, 220, 80))
    draw.text((6, height + label + 4), "room", fill=(255, 220, 80))
    # The row tag sits on top of the column title. Put the row name in the Isaac caption.
    draw.rectangle((0, 0, 70, label), fill=(0, 0, 0))
    draw.rectangle((0, height + label, 70, height + label * 2), fill=(0, 0, 0))
    draw.text((6, 4), "wrist Isaac", fill=(255, 255, 255))
    draw.text((6, height + label + 4), "room Isaac", fill=(255, 255, 255))
    sheet.save(OUT / "sheet.png")
    print(
        f"event=graph_sheet path={OUT / 'sheet.png'} "
        f"wrist_max_abs={wrist['walk_replay_max_abs']:.6g} room_max_abs={room['walk_replay_max_abs']:.6g}",
        flush=True,
    )


def main() -> None:
    import mitsuba as mi

    camera = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
    config = {
        "mitsuba_module": mi.__file__,
        "variant": "cuda_ad_rgb",
        "integrator": "path",
        "max_depth": DEPTH,
        "spp": SPP,
        "seed": SEED,
        "denoiser": False,
        "environment": str(HDR),
        "sun_disk": False,
        "t_bsdf": "conductor Al",
        "arm": "gray 4 cm cubes, gripper_frame_link hidden on the optical axis",
        "pose": "frame 1, INITIAL_JOINTS, wrist_flex=1.57",
        "wrist_film": "512x288 from pose_snapshot.wrist_camera, fov_axis x",
        "room_film": [ROOM_WIDTH, ROOM_HEIGHT],
        "room_lens_mm": camera["lens_mm"],
        "room_sensor_width_mm": camera["sensor_width_mm"],
        "room_origin_m": camera["origin_m"],
        "isaac_wrist": {
            "path": str(ISAAC_WRIST),
            "spp": 64,
            "film_iso": 25600,
            "film": [512, 288],
            "note": "Existing outside-lens capture. Not re-rendered.",
        },
        "isaac_room": {
            "path": str(ISAAC_ROOM),
            "film_iso": 51200,
            "note": "Existing roundtrip capture with the SO-ARM101 at the room camera. Film is 1280x720 in that capture. spp is not in render_report.json. Not re-rendered.",
        },
        "display": "Each Mitsuba PNG scales its own p99 of the per-pixel channel mean to 1, then applies the IEC sRGB transfer. The diff PNG does that to the per-pixel mean absolute difference. Isaac PNGs are the saved 8-bit frames.",
    }
    print("event=graph_configuration " + json.dumps(config), flush=True)
    wrist = _render_pair("wrist")
    room = _render_pair("room")
    _sheet(wrist, room)
    record = {"configuration": config, "wrist": wrist, "room": room}
    (OUT / "compare.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
