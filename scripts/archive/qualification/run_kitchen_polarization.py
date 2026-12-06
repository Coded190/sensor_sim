"""Kitchen_full_33 stereo timing, coarse-polarization still, and graph-replay timing.

The three stages write separate reports. Stereo does not include the coarse
filter. Renderer timing does not include the second eye or SmolVLA.

    .venv/bin/python scripts/qualification/run_kitchen_polarization.py all
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

BUILD_PYTHON = Path("/home/cmoore/src/mitsuba3/build/python")
if os.environ.get("KITCHEN_SOURCE_MITSUBA") == "1":
    sys.path.insert(0, str(BUILD_PYTHON))

import numpy as np
import torch

from scripts.qualification.compare_polarization_cornell_stress import blender_rows_from_mitsuba
from scripts.qualification.compare_polarization_probe import (
    _camera,
    _load_exr,
    build_grid,
    choose_s1_sign,
    circular_difference,
    rec709,
    stokes_components,
)
from scripts.qualification.time_coarse_filter_fps import cycles_clock_seconds, frame_durations
from sensor_sim.polarization.enfeldt import apply_dominant_mirror
from sensor_sim.polarization.kitchen_materials import parameter_images, records_by_blender_name
from sensor_sim.policy.mitsuba_step import _occludes_wrist, _t_piece_matrices
from sensor_sim.policy.pose_snapshot import FRAME_COUNT, build_snapshot
from sensor_sim.policy.robot_meshes import arm_visuals, visual_matrix
from sensor_sim.policy.scene_artifacts import PANEL_CENTER_M, PANEL_POWER_W, PANEL_SIZE_M, REFERENCE_BUDGET_S, T_RGB
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH
from sensor_sim.scene_gen.usd_to_mitsuba import POLARIZATION_CONDUCTOR

OUT = ROOT / "dataset/qualification/polarization_kitchen"
SOURCE_BLEND = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_input/scene.blend"
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
BLEND = OUT / "kitchen_wrist.blend"
BLENDER = ROOT / "tools/blender-4.5.9-linux-x64/blender"
VISIONSIM = Path("/home/cmoore/visionsim")
PYTHON = ROOT / ".venv/bin/python"
COPPER_R0 = 0.6825330733735788
EYE = 0.0325
WRIST = (512, 288)


def snapshots() -> list[dict]:
    model = load_urdf(URDF_PATH)
    return [build_snapshot(model, frame, physics_step=frame) for frame in range(1, FRAME_COUNT + 1)]


def look_matrix(wrist: dict) -> np.ndarray:
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    return np.array(
        mi.ScalarTransform4f.look_at(origin=wrist["origin_m"], target=wrist["target_m"], up=wrist["up"]).matrix,
        dtype=np.float64,
    )


def write_payload() -> None:
    model = load_urdf(URDF_PATH)
    records = arm_visuals(model)
    frames = []
    for snapshot in snapshots():
        wrist = snapshot["wrist_camera"]
        origin = np.asarray(wrist["origin_m"], dtype=np.float64)
        forward = np.asarray(wrist["target_m"], dtype=np.float64) - origin
        forward = forward / np.linalg.norm(forward)
        stem, bar = _t_piece_matrices(np.asarray(snapshot["t_matrix"], dtype=np.float64))
        arm = {}
        for record in records:
            rows = np.asarray(snapshot["link_matrices"][record.link], dtype=np.float64)
            hide = record.link == "gripper_frame_link" and _occludes_wrist(rows, origin, forward)
            arm[record.key] = visual_matrix(rows, record.element, hide=hide).tolist()
        frames.append({
            "frame": int(snapshot["snapshot_id"].split("-")[1]),
            "stem": stem.tolist(),
            "bar": bar.tolist(),
            "camera_blender": blender_rows_from_mitsuba(look_matrix(wrist)).tolist(),
            "arm": arm,
            "joints": snapshot["joint_positions"],
        })
    payload = {
        "source_blend": str(SOURCE_BLEND),
        "destination": str(BLEND),
        "panel_center_m": list(PANEL_CENTER_M),
        "panel_size_m": float(PANEL_SIZE_M[0]),
        "panel_power_w": PANEL_POWER_W,
        "t_rgb": list(T_RGB),
        "arm": [{"name": record.key, "obj": str(ROOT / "reports/policy/robot_meshes" / f"{Path(record.element.filename).stem}.obj"), "rgb": list(record.rgb)} for record in records],
        "frames": frames,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "wrist_payload.json"
    path.write_text(json.dumps(payload))
    environment = os.environ.copy()
    environment["KITCHEN_WRIST_PAYLOAD"] = str(path)
    subprocess.run([str(BLENDER), "-b", "--python", str(ROOT / "scripts/qualification/build_kitchen_wrist_blend.py")], check=True, env=environment)
    print(f"event=scene_contents blend={BLEND} arm={len(records)} ceiling=1 t=1", flush=True)


def _visionsim(output: Path, *, samples: int, width: int, height: int, passes: bool, frame_end: int = 8) -> dict:
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    command = [
        "uv", "run", "--project", str(VISIONSIM), "visionsim", "blender.render-animation",
        str(BLEND), str(output),
        "--frame-start", "1", "--frame-end", str(frame_end),
        "--config.width", str(width), "--config.height", str(height),
        "--config.frames.file-format", "OPEN_EXR", "--config.frames.bit-depth", "32", "--config.frames.exr-codec", "ZIP",
        "--config.max-samples", str(samples), "--config.adaptive-threshold", "0.01",
        "--config.use-denoising", "--config.device-type", "optix",
        "--config.executable", str(BLENDER),
        "--config.log-dir", str(output / "logs"),
        "--config.timeout", "3600",
    ]
    if passes:
        command.extend([
            "--config.include-diffuse-pass", "--config.include-specular-pass",
            "--config.include-transmission-pass", "--config.include-emission-pass",
            "--config.include-materials", "--config.include-normals", "--config.include-points",
            "--config.transmission-pass.exr-codec", "ZIP", "--config.transmission-pass.bit-depth", "32",
            "--config.emission-pass.exr-codec", "ZIP", "--config.emission-pass.bit-depth", "32",
            "--config.diffuse-pass.exr-codec", "ZIP", "--config.diffuse-pass.bit-depth", "32",
            "--config.specular-pass.exr-codec", "ZIP", "--config.specular-pass.bit-depth", "32",
            "--config.normals.bit-depth", "32", "--config.normals.exr-codec", "ZIP", "--config.normals.no-preview",
            "--config.points.bit-depth", "32", "--config.points.exr-codec", "ZIP", "--config.points.no-preview",
        ])
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(VISIONSIM), env=environment, check=False, capture_output=True, text=True)
    wall = time.perf_counter() - started
    log_path = output / "logs" / "job000" / "stdout.log"
    text = log_path.read_text() if log_path.exists() else ""
    if completed.returncode != 0:
        raise RuntimeError(f"VisionSIM exited {completed.returncode}\n{(text or completed.stderr)[-2000:]}")
    durations, mode = frame_durations(cycles_clock_seconds(text))
    steady = durations[1:]
    median = float(statistics.median(steady)) if steady else None
    return {
        "frame_1_seconds": float(durations[0]),
        "median_frames_2_to_8_seconds": median,
        "steady_state_frames_per_second": None if median is None else 1.0 / median,
        "clock": mode,
        "wall_seconds": wall,
        "frames": durations,
    }


def stereo() -> None:
    from sensor_sim.policy.policy_process import PolicyProcess
    from sensor_sim.policy.smolvla_batch import build_batch

    policy = PolicyProcess(OUT / "smolvla")
    ready = policy.start()
    print(
        f"event=smolvla_loaded device={ready.get('policy_device')} load_seconds={ready.get('policy_load_seconds')}",
        flush=True,
    )
    script = OUT / "render_stereo.py"
    script.write_text(STEREO_SCRIPT)
    environment = os.environ.copy()
    environment["KITCHEN_STEREO_BLEND"] = str(BLEND)
    environment["KITCHEN_STEREO_OUT"] = str(OUT / "stereo")
    subprocess.run([str(BLENDER), "-b", "--python", str(script)], check=True, env=environment)
    pairs = json.loads((OUT / "stereo" / "pairs.json").read_text())
    joints = {int(frame["frame"]): frame["joints"] for frame in json.loads((OUT / "wrist_payload.json").read_text())["frames"]}
    held = OUT / "stereo" / "beside_batch"
    held.mkdir(parents=True, exist_ok=True)
    for pair in pairs:
        left = _png(pair["left"])
        right = _png(pair["right"])
        state = np.array([joints[pair["frame"]][name] for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")], dtype=np.float32)
        zeros = {name: np.zeros(left.shape[:2], dtype=np.float32) for name in ("wrist_dolp", "wrist_aolp", "wrist_s1", "wrist_s2", "wrist_s3")}
        built = build_batch(room_rgb=left, wrist_rgb=right, joints=state, panels=zeros)
        if built["polarization_in_batch"]:
            raise RuntimeError("stereo images leaked into the SmolVLA batch")
        np.savez(
            held / f"frame_{pair['frame']:02d}.npz",
            room=built["batch"]["observation.images.room"],
            wrist=built["batch"]["observation.images.wrist"],
            stereo_left=left,
            stereo_right=right,
            task=np.array(built["task"]),
        )
    steady = [row["pair_seconds"] for row in pairs[1:]]
    median = float(statistics.median(steady))
    cycles_device = json.loads((OUT / "stereo" / "cycles_device.json").read_text())
    report = {
        "definition": "Wall time after the keyed pose is applied until both eye images exist. The coarse filter and Mitsuba are not included.",
        "budget_seconds": REFERENCE_BUDGET_S,
        "budget_definition": "50/30 s, scene_artifacts.REFERENCE_BUDGET_S",
        "frame_1_seconds": pairs[0]["pair_seconds"],
        "median_frames_2_to_8_seconds": median,
        "steady_state_frames_per_second": 1.0 / median,
        "within_budget": median <= REFERENCE_BUDGET_S,
        "cycles_device": cycles_device,
        "persistent_data": cycles_device["use_persistent_data"],
        "smolvla": ready,
        "predict_action_chunk": False,
        "polarization_in_batch": False,
        "frames": pairs,
    }
    (OUT / "stereo_policy_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    policy.close()
    print(f"event=stereo_policy median_s={median:.4f} budget_s={REFERENCE_BUDGET_S:.4f} within={int(median <= REFERENCE_BUDGET_S)}", flush=True)


def _png(path: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def material_table(names: list[str]) -> dict[str, dict]:
    manifest = json.loads((BUNDLE / "room_scene_manifest.json").read_text())
    extras = {
        "policy_t": {"polarization_class": POLARIZATION_CONDUCTOR, "r0": COPPER_R0},
        "t_stem": {"polarization_class": POLARIZATION_CONDUCTOR, "r0": COPPER_R0},
        "t_bar": {"polarization_class": POLARIZATION_CONDUCTOR, "r0": COPPER_R0},
    }
    return records_by_blender_name(names, manifest["materials"], extras)


def coarse_frame(render: Path, frame: str) -> dict:
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    token = frame
    diffuse = (_load_exr(render / "diffuse/direct" / token) + _load_exr(render / "diffuse/indirect" / token)) * _load_exr(render / "diffuse/color" / token)
    glossy_d = _load_exr(render / "specular/direct" / token) * _load_exr(render / "specular/color" / token)
    glossy_i = _load_exr(render / "specular/indirect" / token) * _load_exr(render / "specular/color" / token)
    transmitted = (_load_exr(render / "transmission/direct" / token) + _load_exr(render / "transmission/indirect" / token)) * _load_exr(render / "transmission/color" / token)
    emitted = _load_exr(render / "emission" / token)
    combined = _load_exr(render / "frames" / token)
    residual = combined - (diffuse + glossy_d + glossy_i + transmitted + emitted)
    ids = _load_exr(render / "materials" / token)
    names = {int(key): value for key, value in json.loads((render / "materials" / "indices.json").read_text()).items()}
    params = parameter_images(ids, names, material_table(list(names.values())))
    print(
        f"event=material_match unmatched_fraction={params['unmatched_fraction']:.4f} unmatched_pixels={params['unmatched_pixels']}",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2w = torch.from_numpy(_camera(render / "frames/transforms.db")).to(device=device, dtype=torch.float32)
    started = time.perf_counter()
    result = apply_dominant_mirror(
        diffuse=torch.from_numpy(diffuse).to(device),
        glossy_direct=torch.from_numpy(glossy_d).to(device),
        glossy_indirect=torch.from_numpy(glossy_i).to(device),
        emission=torch.from_numpy(emitted + residual).to(device),
        transmission=torch.from_numpy(transmitted).to(device),
        normal_camera=torch.from_numpy(_load_exr(render / "normals" / token)).to(device),
        position_world=torch.from_numpy(_load_exr(render / "points" / token)).to(device),
        c2w=c2w,
        ior=torch.from_numpy(params["ior"]).to(device),
        metalness=torch.from_numpy(params["metalness"]).to(device),
        r0=torch.from_numpy(params["r0"]).to(device),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    filter_seconds = time.perf_counter() - started
    arrays = {name: result[name].detach().float().cpu().numpy() for name in ("beauty", "s0", "s1", "s2", "dolp", "aolp")}
    luma0 = rec709(arrays["s0"])
    safe = luma0 > 1e-4
    expected = np.sqrt(rec709(arrays["s1"]) ** 2 + rec709(arrays["s2"]) ** 2) / np.maximum(luma0, 1e-4)
    error = float(np.max(np.abs(arrays["dolp"][safe] - expected[safe])))
    if error > 1e-4:
        raise RuntimeError(f"coarse DoLP disagrees with sqrt(S1^2+S2^2)/S0 by {error}")
    arrays["filter_seconds"] = filter_seconds
    arrays["dolp_identity_max_abs"] = error
    arrays["unmatched_fraction"] = params["unmatched_fraction"]
    return arrays


def _source_env() -> dict[str, str]:
    return {
        **os.environ,
        "KITCHEN_SOURCE_MITSUBA": "1",
        "PYTHONPATH": f"{BUILD_PYTHON}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
    }


def quality() -> None:
    render = OUT / "quality_passes"
    _visionsim(render, samples=256, width=256, height=256, passes=True, frame_end=1)
    subprocess.run([str(PYTHON), str(Path(__file__)), "mitsuba-still"], check=True, env=_source_env())
    assemble_quality()


def assemble_quality() -> None:
    render = OUT / "quality_passes"
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    forward = stokes_components(np.array(mi.Bitmap(str(OUT / "mitsuba" / "stokes_256.exr"))))
    coarse = coarse_frame(render, "0000/001.exr")
    sign = choose_s1_sign(forward["aolp"], rec709(coarse["s1"]), rec709(coarse["s2"]), forward["dolp"] >= 0.2)
    factor = int(sign["s1_sign"])
    packed = {
        "beauty": coarse["beauty"].astype(np.float64),
        "s0_luma": rec709(coarse["s0"]),
        "s1_luma": factor * rec709(coarse["s1"]),
        "s2_luma": rec709(coarse["s2"]),
        "dolp": coarse["dolp"].astype(np.float64),
        "aolp": np.arctan2(rec709(coarse["s2"]), factor * rec709(coarse["s1"])) * 0.5,
    }
    figure = OUT / "figures" / "grid.png"
    summary = build_grid(
        forward, packed, 1, figure,
        note="Kitchen wrist, 256², 256 samples. One Stokes image. Difference row is coarse minus Mitsuba.",
        include_differences=False, difference_row=True, use_coarse_aolp=True,
    )
    physical = (forward["dolp"] >= 0.2) & (forward["dolp"] <= 1.0) & (forward["s0"] > 0.001)
    report = {
        "dolp_definition": "sqrt(S1_luma^2 + S2_luma^2) / S0_luma for both rows, from the same S1 and S2",
        "dolp_identity_max_abs": coarse["dolp_identity_max_abs"],
        "unmatched_material_fraction": coarse["unmatched_fraction"],
        "physical_definition": "Mitsuba DoLP in [0.2, 1] and S0 luma > 0.001",
        "physical_pixels": int(physical.sum()),
        "mitsuba_mean_dolp": float(forward["dolp"][physical].mean()) if physical.any() else None,
        "coarse_mean_dolp": float(coarse["dolp"][physical].mean()) if physical.any() else None,
        "mean_absolute_dolp_difference": float(np.mean(np.abs(forward["dolp"][physical] - coarse["dolp"][physical]))) if physical.any() else None,
        "mean_absolute_circular_aolp_difference": float(np.mean(np.abs(circular_difference(forward["aolp"], packed["aolp"])[physical]))) if physical.any() else None,
        "mitsuba_mean_s0": float(forward["s0"][physical].mean()) if physical.any() else None,
        "coarse_mean_s0": float(packed["s0_luma"][physical].mean()) if physical.any() else None,
        "highlight": summary,
        "s1_sign": sign,
    }
    figure.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"event=quality_grid path={figure} dolp_identity={coarse['dolp_identity_max_abs']:.3g}", flush=True)


def _kitchen_scene(width: int, height: int, spp: int) -> dict:
    from sensor_sim.policy.mitsuba_step import load_kitchen_scene
    from sensor_sim.scene_gen.robot_kinematics import load_urdf as load

    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(load(URDF_PATH).links))
    snap = snapshots()[0]
    snap["wrist_camera"]["width"] = width
    snap["wrist_camera"]["height"] = height
    from sensor_sim.policy.mitsuba_step import apply_snapshot

    apply_snapshot(scene, snap)
    scene["sensor"]["sampler"]["sample_count"] = int(spp)
    return scene


def _mitsuba_still() -> None:
    from sensor_sim.policy.mitsuba_step import render_wrist

    scene = _kitchen_scene(256, 256, 256)
    render_wrist(scene, OUT / "mitsuba" / "stokes_256.exr", 256, 11)
    print("event=mitsuba_still spp=256 resolution=256", flush=True)


def replay_mitsuba(samples: tuple[int, ...] = (1, 16), dest: Path | None = None) -> None:
    from sensor_sim.policy.mitsuba_step import apply_snapshot, render_wrist
    import mitsuba as mi

    rows = []
    for spp in samples:
        log_path = OUT / f"graph_replay_spp{spp}.log"
        log_path.write_text("")
        mi.set_log_level(mi.LogLevel.Info)
        mi.logger().add_appender(mi.StreamAppender(str(log_path)))
        scene = _kitchen_scene(*WRIST, spp)
        times = []
        for index, snapshot in enumerate(snapshots(), start=1):
            snapshot["wrist_camera"]["width"], snapshot["wrist_camera"]["height"] = WRIST
            apply_snapshot(scene, snapshot)
            if index == 1:
                scene["sensor"]["sampler"]["sample_count"] = int(spp)
            started = time.perf_counter()
            render_wrist(scene, OUT / "mitsuba_replay" / f"spp{spp}" / f"{index:03d}.exr", spp, 11)
            times.append(time.perf_counter() - started)
            print(f"event=graph_frame spp={spp} frame={index} seconds={times[-1]:.4f}", flush=True)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        records = text.count("Computation graph recorded")
        replays = text.count("event=graph_replay")
        print(f"event=graph_check spp={spp} records={records} replays={replays}", flush=True)
        if replays < 1 or records != 1:
            raise RuntimeError(f"graph replay failed for spp {spp}: records={records} replays={replays}")
        steady = times[1:]
        median = float(statistics.median(steady))
        rows.append({
            "renderer": "mitsuba_graph_replay",
            "samples": spp,
            "frame_1_seconds": times[0],
            "median_frames_2_to_8_seconds": median,
            "steady_state_frames_per_second": 1.0 / median,
            "includes_optix_denoise": True,
        })
    destination = dest or (OUT / "mitsuba_replay_times.json")
    destination.write_text(json.dumps(rows, indent=2) + "\n")
    print("event=mitsuba_replay_done", flush=True)


def replay_coarse(samples: tuple[int, ...] = (1, 16), mitsuba_path: Path | None = None, dest: Path | None = None) -> None:
    rows = json.loads((mitsuba_path or (OUT / "mitsuba_replay_times.json")).read_text())
    coarse_rows = []
    for spp in samples:
        render = OUT / f"timing_passes_spp{spp}"
        clocks = _visionsim(render, samples=spp, width=WRIST[0], height=WRIST[1], passes=True)
        filters = []
        for index in range(1, 9):
            arrays = coarse_frame(render, f"0000/{index:03d}.exr")
            filters.append(arrays["filter_seconds"])
            print(f"event=coarse_filter spp={spp} frame={index} seconds={arrays['filter_seconds']:.4f}", flush=True)
        steady_filter = float(statistics.median(filters[1:]))
        total = clocks["median_frames_2_to_8_seconds"] + steady_filter
        coarse_rows.append({
            "renderer": "coarse_one_eye",
            "samples": spp,
            "cycles_median_seconds": clocks["median_frames_2_to_8_seconds"],
            "filter_median_seconds": steady_filter,
            "median_frames_2_to_8_seconds": total,
            "steady_state_frames_per_second": 1.0 / total,
            "frame_1_cycles_seconds": clocks["frame_1_seconds"],
        })
    quality = json.loads((OUT / "figures" / "grid.json").read_text())
    report = {
        "definition": "One wrist view, 512x288. Frame 1 is the load. The median uses frames 2-8. Stereo and SmolVLA are not included.",
        "steady_seconds_definition": "Median wall time of frames 2-8. Coarse adds the Cycles frame median and the filter median. Mitsuba includes OptiX denoise of RGB and S0.",
        "frames_per_second_definition": "1 / steady_seconds",
        "coarse": coarse_rows,
        "mitsuba": rows,
        "quality_still": {
            "source": "figures/grid.json",
            "physical_definition": quality["physical_definition"],
            "physical_pixels": quality["physical_pixels"],
            "mitsuba_mean_dolp": quality["mitsuba_mean_dolp"],
            "coarse_mean_dolp": quality["coarse_mean_dolp"],
            "mean_absolute_dolp_difference": quality["mean_absolute_dolp_difference"],
            "mean_absolute_circular_aolp_difference": quality["mean_absolute_circular_aolp_difference"],
            "mitsuba_mean_s0": quality["mitsuba_mean_s0"],
            "coarse_mean_s0": quality["coarse_mean_s0"],
        },
        "stereo_policy_median_seconds_not_used": True,
    }
    destination = dest or (OUT / "renderer_timing.json")
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"event=renderer_timing path={destination}", flush=True)


STEREO_SCRIPT = r'''
import json, os, time
from pathlib import Path
import bpy
from mathutils import Vector

blend = os.environ["KITCHEN_STEREO_BLEND"]
out = Path(os.environ["KITCHEN_STEREO_OUT"])
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.cycles.denoising_use_gpu = True
scene.render.use_persistent_data = True
scene.render.resolution_x = 512
scene.render.resolution_y = 288
scene.render.image_settings.file_format = "PNG"
preferences = bpy.context.preferences.addons["cycles"].preferences
preferences.refresh_devices()
for device in preferences.devices:
    device.use = device.type == "OPTIX"
preferences.compute_device_type = "OPTIX"
scene.cycles.device = "GPU"
device_report = {
    "compute_device_type": preferences.compute_device_type,
    "cycles_device": scene.cycles.device,
    "denoising_use_gpu": bool(scene.cycles.denoising_use_gpu),
    "use_persistent_data": bool(scene.render.use_persistent_data),
    "devices": [{"name": device.name, "type": device.type, "use": bool(device.use)} for device in preferences.devices],
}
print("event=cycles_device " + json.dumps(device_report), flush=True)
(out / "cycles_device.json").write_text(json.dumps(device_report, indent=2) + "\n")
camera = scene.camera
pairs = []
for frame in range(1, 9):
    pose_started = time.perf_counter()
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    pose_seconds = time.perf_counter() - pose_started
    base = camera.matrix_world.copy()
    eyes = {}
    started = time.perf_counter()
    for name, offset in (("left", (-0.0325, 0.0, 0.0)), ("right", (0.0325, 0.0, 0.0))):
        offset_started = time.perf_counter()
        camera.matrix_world = base.copy()
        camera.location += camera.matrix_world.to_3x3() @ Vector(offset)
        bpy.context.view_layer.update()
        offset_seconds = time.perf_counter() - offset_started
        print(f"event=camera_offset frame={frame} eye={name} x={offset[0]} seconds={offset_seconds:.4f}", flush=True)
        path = out / f"frame_{frame:02d}_{name}.png"
        scene.render.filepath = str(path)
        print(f"event=eye_begin frame={frame} eye={name}", flush=True)
        eye_started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        render_seconds = time.perf_counter() - eye_started
        eyes[name] = {"path": str(path), "seconds": render_seconds, "offset_seconds": offset_seconds}
        print(f"event=stereo_eye frame={frame} eye={name} seconds={render_seconds:.4f} offset_seconds={offset_seconds:.4f}", flush=True)
    pair = time.perf_counter() - started
    print(f"event=stereo_pair frame={frame} seconds={pair:.4f} pose_seconds={pose_seconds:.4f}", flush=True)
    pairs.append({"frame": frame, "left": eyes["left"]["path"], "right": eyes["right"]["path"], "pair_seconds": pair, "pose_seconds": pose_seconds, "eyes": eyes})
(out / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
'''


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in {"all", "scene"}:
        write_payload()
    if stage in {"all", "stereo"}:
        stereo()
    if stage in {"all", "quality"}:
        quality()
    if stage == "quality-report":
        assemble_quality()
    if stage == "mitsuba-still":
        _mitsuba_still()
    if stage in {"all", "replay"}:
        subprocess.run([str(PYTHON), str(Path(__file__)), "replay-mitsuba"], check=True, env=_source_env())
        replay_coarse()
    if stage == "replay-mitsuba":
        samples = tuple(int(item) for item in sys.argv[2].split(",")) if len(sys.argv) > 2 else (1, 16)
        tag = "_".join(str(item) for item in samples)
        dest = None if samples == (1, 16) else OUT / f"mitsuba_replay_spp{tag}.json"
        replay_mitsuba(samples, dest)
    if stage == "timing-spp":
        samples = tuple(int(item) for item in sys.argv[2].split(","))
        tag = "_".join(str(item) for item in samples)
        mitsuba_path = OUT / f"mitsuba_replay_spp{tag}.json"
        subprocess.run([str(PYTHON), str(Path(__file__)), "replay-mitsuba", sys.argv[2]], check=True, env=_source_env())
        replay_coarse(samples, mitsuba_path, OUT / f"renderer_timing_spp{tag}.json")


if __name__ == "__main__":
    main()
