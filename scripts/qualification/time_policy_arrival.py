"""Time each sensor until its measurement is in the policy observation.

Entry point:

    .venv/bin/python scripts/qualification/time_policy_arrival.py --scene kitchen1 --method rgb --frames 1 --max-samples 1

Call chain:

    time_policy_arrival.py
      -> one persistent Cycles OptiX render for that method's frame range
      -> CUDA Enfeldt, CUDA SPAD, the CPU emulate worker, or Mitsuba Stokes
      -> policy_arrival.assemble_packet
           -> observation_sync.release
           -> smolvla_batch.build_batch
      -> policy_arrival.median_arrival over frames 2-8
      -> timing.json, steps.jsonl, and the bar chart

``policy_arrival_seconds`` is render_seconds + emulate_seconds + pack_seconds.
It ends when ``build_batch`` returns. The SmolVLA model is not called.
``render_seconds`` for Cycles is that frame's Cycles clock inside one OptiX
process, plus the load into an array. Frame 1 includes scene load.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
MITSUBA_PYTHON = Path("/home/cmoore/src/mitsuba3/build/python")
VISIONSIM_BIN = Path("/home/cmoore/visionsim/.venv/bin/visionsim")
VISIONSIM_PY = Path("/home/cmoore/visionsim/.venv/bin/python")
BLENDER = ROOT / "tools/blender-4.5.9-linux-x64/blender"
OUT_ROOT = ROOT / "reports/policy/policy_arrival"
WORKER = Path(__file__).with_name("policy_arrival_worker.py")

sys.path.insert(0, str(MITSUBA_PYTHON))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/qualification"))
os.environ["DRJIT_NO_RTLD_DEEPBIND"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(MITSUBA_PYTHON), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
)

from sensor_sim.policy.policy_arrival import (  # noqa: E402
    METHODS,
    WrongDevice,
    accept_device,
    assemble_packet,
    draw_arrival_chart,
    median_arrival,
    method_by_name,
    method_record,
    optimized_value,
    placeholder_panels,
    stokes_xml_with_reuse,
    scene_report,
)
from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS  # noqa: E402
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS  # noqa: E402

VISIONSIM = Path("/home/cmoore/visionsim")
SCENES = {
    "kitchen1": {
        "blend": ROOT / "reports/multimodal_frames/kitchen1/props/scene.blend",
        "frame": 490,
        "stokes_xml": ROOT / "reports/multimodal_frames/kitchen1/work/mitsuba/scene_stokes.xml",
    },
    "kitchen_full_33": {
        "blend": ROOT / "reports/multimodal_frames/kitchen_full_33/props/scene.blend",
        "frame": 1,
        "bundle": ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle",
        "geometry": ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry",
    },
    "cube": {
        "blend": VISIONSIM / "tests/test_files/scenes/cube.blend",
        "frame": 1,
    },
    "diningroom": {
        "blend": VISIONSIM / "examples/assets/diningroom.blend",
        "frame": 1,
    },
    "ultramodern": {
        "blend": VISIONSIM / "examples/assets/ultramodern.blend",
        "frame": 1,
    },
    "visionsim_kitchen1": {
        "blend": VISIONSIM / "examples/assets/kitchen1.blend",
        "frame": 1,
    },
}

PASS_FLAGS = {
    "rgb": [],
    "depth": ["--config.include-depths", "--config.no-include-frames"],
    "normals": ["--config.include-normals", "--config.no-include-frames"],
    "flow": ["--config.include-flows", "--config.no-include-frames"],
    "segmentation": ["--config.include-segmentations", "--config.no-include-frames"],
    "materials": ["--config.include-materials", "--config.no-include-frames"],
    "points": ["--config.include-points", "--config.no-include-frames"],
    "diffuse": ["--config.include-diffuse-pass", "--config.no-include-frames"],
    "specular": ["--config.include-specular-pass", "--config.no-include-frames"],
    "transmission": ["--config.include-transmission-pass", "--config.no-include-frames"],
    "emission": ["--config.include-emission-pass", "--config.no-include-frames"],
    "thermal": ["--config.include-thermal", "--config.no-include-frames", "--config.thermal.device", "cuda"],
    "sequence": [],
}

PASS_DIR = {
    "rgb": "frames",
    "depth": "depths",
    "normals": "normals",
    "flow": "flows",
    "segmentation": "segmentations",
    "materials": "materials",
    "points": "points",
    "emission": "emission",
    "diffuse": "diffuse/direct",
    "specular": "specular/direct",
    "transmission": "transmission/direct",
    "thermal": "thermal_radiance",
    "sequence": "frames",
}

COARSE_FLAGS = [
    "--config.include-diffuse-pass",
    "--config.include-specular-pass",
    "--config.include-transmission-pass",
    "--config.include-emission-pass",
    "--config.include-normals",
    "--config.include-points",
    "--config.no-include-frames",
]

TIME_PATTERN = re.compile(r"Time:(\d+):(\d+(?:\.\d+)?)")
FINISHED_LINE = re.compile(r"Fra:(\d+).*Time:(\d+):(\d+(?:\.\d+)?).*Finished")
CPU_METHODS = {"events", "temporal_rgb", "imu", "itof"}

PROBE = """
import bpy
import sys
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
preferences = bpy.context.preferences.addons["cycles"].preferences
preferences.refresh_devices()
for device in preferences.devices:
    device.use = device.type == "OPTIX"
preferences.compute_device_type = "OPTIX"
scene.cycles.device = "GPU"
optix = [device.name for device in preferences.devices if device.use and device.type == "OPTIX"]
print(
    "event=cycles_probe compute_device_type=%s cycles_device=%s optix_devices=%s"
    % (preferences.compute_device_type, scene.cycles.device, ",".join(optix)),
    flush=True,
)
if preferences.compute_device_type != "OPTIX" or scene.cycles.device != "GPU" or not optix:
    sys.exit(2)
"""

POSE_DUMP = """
import bpy, json, sys
scene = bpy.context.scene
camera = scene.camera
start = int(sys.argv[sys.argv.index("--") + 1])
count = int(sys.argv[sys.argv.index("--") + 2])
destination = sys.argv[sys.argv.index("--") + 3]
frames = []
for frame in range(start, start + count):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    matrix = [[float(camera.matrix_world[row][col]) for col in range(4)] for row in range(4)]
    frames.append(matrix)
open(destination, "w", encoding="utf-8").write(json.dumps(frames))
print("event=poses frames=%s" % len(frames), flush=True)
"""


def joints() -> np.ndarray:
    return np.asarray([INITIAL_JOINTS[name] for name in CONTROLLED_JOINTS], dtype=np.float32)


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float32)
    if values.size and float(np.nanmax(values)) > 1.0:
        values = values / 255.0
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4).astype(np.float32)


def frame_file(root: Path, frame: int) -> Path:
    stem = f"{frame % 1000:03d}"
    folder = root / f"{frame // 1000:04d}"
    for suffix in (".png", ".exr"):
        direct = folder / f"{stem}{suffix}"
        if direct.is_file():
            return direct
    found = sorted(path for path in root.rglob(f"{stem}.*") if path.suffix.lower() in {".png", ".exr"} and path.is_file())
    if not found:
        raise FileNotFoundError(f"event=frame_missing root={root} frame={frame}")
    return found[0]


def ensure_variant() -> str:
    import mitsuba as mi

    if not mi.variant():
        mi.set_variant("cuda_ad_spectral_polarized")
    mi.set_log_level(mi.LogLevel.Info)
    current = str(mi.variant())
    if "cuda" not in current:
        raise WrongDevice("mitsuba_stokes", "cuda_ad_spectral_polarized", "cpu")
    return current


def load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".png":
        from PIL import Image

        return np.asarray(Image.open(path))
    ensure_variant()
    import mitsuba as mi

    return np.asarray(np.array(mi.Bitmap(str(path))), dtype=np.float32)


def cycles_clock_seconds(log_text: str) -> list[tuple[bool, float]]:
    clocks = []
    for line in log_text.splitlines():
        match = TIME_PATTERN.search(line)
        if match is None:
            continue
        clocks.append(("Finished" in line, int(match.group(1)) * 60.0 + float(match.group(2))))
    return clocks


def frame_durations(clocks: list[tuple[bool, float]]) -> list[float]:
    """Per-frame Cycles seconds. A resetting clock uses each Finished value."""
    finished = [seconds for is_finished, seconds in clocks if is_finished]
    times = [seconds for _is_finished, seconds in clocks]
    decreasing = any(times[index] + 1e-9 < times[index - 1] for index in range(1, len(times)))
    if not finished:
        return []
    if decreasing or len(finished) < 2:
        return finished
    durations = [finished[0]]
    durations.extend(finished[index] - finished[index - 1] for index in range(1, len(finished)))
    return durations


def durations_for_frames(log_text: str, start: int, end: int) -> list[float]:
    """Seconds for each blend frame.

    Thermal renders two Cycles passes per frame, so a resetting clock sums every
    Finished line for that frame. An accumulated clock uses the last Finished
    value of each frame minus the previous frame.
    """
    grouped: dict[int, list[float]] = {frame: [] for frame in range(start, end + 1)}
    ordered: list[float] = []
    for line in log_text.splitlines():
        if "Finished" not in line:
            continue
        match = FINISHED_LINE.search(line)
        if match is None:
            continue
        frame = int(match.group(1))
        seconds = int(match.group(2)) * 60.0 + float(match.group(3))
        if frame not in grouped:
            continue
        grouped[frame].append(seconds)
        ordered.append(seconds)
    missing = [frame for frame in range(start, end + 1) if not grouped[frame]]
    if missing:
        raise RuntimeError(f"event=cycles_clock missing={missing}")
    decreasing = any(ordered[index] + 1e-9 < ordered[index - 1] for index in range(1, len(ordered)))
    if decreasing or len(ordered) < 2:
        return [sum(grouped[frame]) for frame in range(start, end + 1)]
    durations: list[float] = []
    previous: float | None = None
    for frame in range(start, end + 1):
        current = grouped[frame][-1]
        durations.append(current if previous is None else current - previous)
        previous = current
    return durations


def probe_optix(work: Path) -> None:
    script = work / "cycles_probe.py"
    script.write_text(PROBE, encoding="utf-8")
    log_path = work / "cycles_probe.log"
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run([str(BLENDER), "-b", "--python", str(script)], stdout=handle, stderr=subprocess.STDOUT, check=False)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    print(text, end="" if text.endswith("\n") or not text else "\n", flush=True)
    if completed.returncode != 0 or "compute_device_type=OPTIX" not in text:
        raise WrongDevice("rgb", "optix", "cpu")


def _render_log_text(out: Path, captured: Path) -> str:
    """Cycles prints ``Time:`` to the job log, not the parent process log."""
    parts = [captured.read_text(encoding="utf-8", errors="replace")]
    log_dir = out / "logs"
    if log_dir.is_dir():
        for path in sorted(log_dir.rglob("*.log")):
            parts.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def render_range(blend: Path, out: Path, start: int, end: int, samples: int, extra: list[str], timeout: float, *, width: int | None, height: int | None, denoise: bool) -> list[float]:
    """One OptiX process for the whole range, so persistent data stays resident."""
    out.mkdir(parents=True, exist_ok=True)
    command = [
        str(VISIONSIM_BIN),
        "blender.render-animation",
        str(blend),
        str(out),
        "--frame-start",
        str(start),
        "--frame-end",
        str(end),
        "--config.jobs",
        "1",
        "--config.max-samples",
        str(samples),
        "--config.adaptive-threshold",
        "0",
        "--config.use-denoising" if denoise else "--config.no-use-denoising",
        "--config.no-allow-skips",
        "--config.executable",
        str(BLENDER),
        "--config.device-type",
        "optix",
        "--config.log-dir",
        str(out / "logs"),
        *extra,
    ]
    if width is not None:
        command.extend(["--config.width", str(width)])
    if height is not None:
        command.extend(["--config.height", str(height)])
    log_path = out / "visionsim.log"
    print(f"event=exec frame_start={start} frame_end={end} cmd={' '.join(command)}", flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    text = _render_log_text(out, log_path)
    if "Activated device" in text and "OPTIX" not in text:
        raise WrongDevice("rgb", "optix", "cpu")
    if "OPTIX" in text and ", CPU" in text:
        print("event=cycles_devices optix=1 cpu_alongside=1", flush=True)
    if completed.returncode != 0:
        tail = " ".join(text.splitlines()[-12:])
        raise RuntimeError(f"event=render_failed code={completed.returncode} tail={tail}")
    durations = durations_for_frames(text, start, end)
    expected = end - start + 1
    print(
        f"event=cycles_clock frames={expected} first_s={durations[0]:.4f} last_s={durations[-1]:.4f}",
        flush=True,
    )
    return durations


def load_pass(out: Path, folder: str, frame: int) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    array = load_array(frame_file(out / folder, frame))
    return array, time.perf_counter() - started


def load_component(out: Path, folder: str, frame: int) -> np.ndarray:
    array, _seconds = load_pass(out, folder, frame)
    return np.asarray(array[:, :, :3], dtype=np.float32)


def dump_poses(blend: Path, start: int, count: int, destination: Path) -> list:
    script = destination.with_suffix(".py")
    script.write_text(POSE_DUMP, encoding="utf-8")
    subprocess.run(
        [str(BLENDER), "-b", str(blend), "--python", str(script), "--", str(start), str(count), str(destination)],
        check=True,
    )
    return json.loads(destination.read_text(encoding="utf-8"))


def spad_cuda(linear: np.ndarray) -> np.ndarray:
    import torch

    if not torch.cuda.is_available():
        raise WrongDevice("spad", "cuda", "cpu")
    image = torch.as_tensor(np.ascontiguousarray(linear), dtype=torch.float32, device="cuda")
    probability = (1.0 - torch.exp(-image.clamp(min=0.0))).clamp(0.0, 1.0)
    bits = torch.bernoulli(probability)
    torch.cuda.synchronize()
    return bits.detach().cpu().numpy().astype(np.uint8)


def coarse_arrays(out: Path, frame: int, c2w: np.ndarray) -> tuple[np.ndarray, dict, float, float]:
    import torch

    from sensor_sim.polarization.enfeldt import apply_dominant_mirror

    if not torch.cuda.is_available():
        raise WrongDevice("coarse_polarization", "cuda", "cpu")
    load_started = time.perf_counter()
    diffuse = (load_component(out, "diffuse/direct", frame) + load_component(out, "diffuse/indirect", frame)) * load_component(out, "diffuse/color", frame)
    glossy_direct = load_component(out, "specular/direct", frame) * load_component(out, "specular/color", frame)
    glossy_indirect = load_component(out, "specular/indirect", frame) * load_component(out, "specular/color", frame)
    transmission = (load_component(out, "transmission/direct", frame) + load_component(out, "transmission/indirect", frame)) * load_component(out, "transmission/color", frame)
    emission = load_component(out, "emission", frame)
    device = torch.device("cuda")
    tensors = {
        "diffuse": torch.from_numpy(np.ascontiguousarray(diffuse)).to(device),
        "glossy_direct": torch.from_numpy(np.ascontiguousarray(glossy_direct)).to(device),
        "glossy_indirect": torch.from_numpy(np.ascontiguousarray(glossy_indirect)).to(device),
        "emission": torch.from_numpy(np.ascontiguousarray(emission)).to(device),
        "transmission": torch.from_numpy(np.ascontiguousarray(transmission)).to(device),
        "normal_camera": torch.from_numpy(np.ascontiguousarray(load_component(out, "normals", frame))).to(device),
        "position_world": torch.from_numpy(np.ascontiguousarray(load_component(out, "points", frame))).to(device),
        "c2w": torch.from_numpy(np.asarray(c2w, dtype=np.float32)).to(device),
    }
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    result = apply_dominant_mirror(**tensors)
    end_event.record()
    end_event.synchronize()
    filter_seconds = float(start_event.elapsed_time(end_event)) / 1000.0
    dolp = result["dolp"].detach().float().cpu().numpy()
    panels = placeholder_panels(*dolp.shape[:2])
    panels["wrist"] = np.clip(result["s0"].detach().float().cpu().numpy()[:, :, :3], 0.0, 1.0).astype(np.float32)
    panels["wrist_dolp"] = dolp.astype(np.float32)
    panels["wrist_aolp"] = result["aolp"].detach().float().cpu().numpy().astype(np.float32)
    panels["wrist_s1"] = result["s1"].detach().float().cpu().numpy().mean(axis=2).astype(np.float32)
    panels["wrist_s2"] = result["s2"].detach().float().cpu().numpy().mean(axis=2).astype(np.float32)
    return dolp, panels, filter_seconds, load_seconds


def capture_output(path: Path, fn):
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    handle = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.dup2(handle, 1)
        os.dup2(handle, 2)
        return fn()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(handle)
        os.close(saved_out)
        os.close(saved_err)


def prepare_mesh_parameterizations(loaded) -> int:
    """Build UV parameterizations before the first frozen render.

    Area-light sampling calls ``eval_parameterization``. On a mesh that call
    copies host UV positions with ``dr::load`` the first time. Inside a graph
    record that source pointer is not a Dr.Jit input, and the record stops.
    """
    import drjit as dr
    import mitsuba as mi

    point = mi.Point2f(0.2, 0.8)
    prepared = 0
    for shape in loaded.shapes():
        try:
            shape.eval_parameterization(point)
        except Exception:
            continue
        prepared += 1
    dr.eval()
    return prepared


def prepare_bitmap_distributions(loaded) -> int:
    """Build bitmap importance maps before the first frozen render.

    An area light with a bitmap radiance calls ``Texture::pdf_position``.
    The first call builds a ``DiscreteDistribution2D`` by copying host texels.
    That copy is not a frozen-graph input, so the record stops unless the
    distribution already exists.
    """
    import drjit as dr
    import mitsuba as mi

    uv = mi.Point2f(0.3, 0.7)
    prepared = 0
    seen: set[int] = set()
    for entry in mi.traverse(loaded).properties.values():
        node = entry[2]
        if id(node) in seen or type(node).__name__ != "Texture":
            continue
        seen.add(id(node))
        node.pdf_position(uv)
        prepared += 1
    dr.eval()
    return prepared


class MitsubaCache:
    """One loaded scene. Frame 1 records or loads. Later frames render again."""

    def __init__(self) -> None:
        self.bundle = None
        self.xml = None
        self.model = None

    def render_bundle(self, scene_paths: dict, frame_index: int, spp: int, exr: Path, log_path: Path, *, reuse: bool) -> np.ndarray:
        from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene, render_wrist
        from sensor_sim.policy.pose_snapshot import build_snapshot
        from sensor_sim.scene_gen.robot_kinematics import load_urdf
        from sensor_sim.scene_gen.start_state import URDF_PATH

        ensure_variant()
        slot = "reuse" if reuse else "plain"
        if self.bundle is None or self.bundle[0] != slot:
            if self.model is None:
                self.model = load_urdf(URDF_PATH)
            scene = load_kitchen_scene(scene_paths["bundle"], scene_paths["geometry"], list(self.model.links))
            if not reuse:
                integrator = scene.get("integrator")
                if isinstance(integrator, dict):
                    integrator.pop("reuse_graph", None)
            self.bundle = (slot, scene)
        scene = self.bundle[1]
        snapshot = build_snapshot(self.model, frame_index, physics_step=frame_index)
        apply_snapshot(scene, snapshot)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return capture_output(log_path, lambda: render_wrist(scene, exr, spp, 7))

    def render_xml(self, xml: Path, spp: int, log_path: Path, *, reuse: bool) -> np.ndarray:
        import mitsuba as mi

        ensure_variant()
        slot = "reuse" if reuse else "plain"
        if self.xml is None or self.xml[0] != slot:
            text = Path(xml).read_text(encoding="utf-8")
            if reuse:
                text = stokes_xml_with_reuse(text)
            previous = Path.cwd()
            os.chdir(xml.parent)
            try:
                loaded = mi.load_string(text)
            finally:
                os.chdir(previous)
            self.xml = (slot, loaded)
            prepared = prepare_mesh_parameterizations(loaded)
            textures = prepare_bitmap_distributions(loaded) if reuse else 0
            print(
                f"event=mesh_parameterization scene=kitchen1 slot={slot} "
                f"prepared={prepared} bitmap_distributions={textures}",
                flush=True,
            )
        loaded = self.xml[1]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return capture_output(log_path, lambda: np.array(mi.render(loaded, spp=int(spp), seed=7)))


class EmulateWorker:
    def __init__(self) -> None:
        self.process = subprocess.Popen(
            [str(VISIONSIM_PY), str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def request(self, job: dict) -> dict:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("event=worker_died")
        payload = json.loads(line)
        if not payload.get("ok"):
            raise RuntimeError(payload.get("error", "event=worker_failed"))
        return payload

    def close(self) -> None:
        if self.process.poll() is None and self.process.stdin is not None:
            self.process.stdin.close()
            self.process.wait(timeout=10)


def pack(method: str, array: np.ndarray, panels: dict | None = None) -> dict:
    if array.ndim == 3 and array.shape[2] >= 3:
        room = np.ascontiguousarray(array[:, :, :3])
    else:
        room = np.zeros((2, 2, 3), dtype=np.uint8)
    return assemble_packet(
        measurement=array,
        measurement_key=f"observation.images.{method}",
        room_rgb=room,
        joints=joints(),
        panels=panels or placeholder_panels(),
    )


def finish_row(spec, produced: dict, frame_index: int, blend_frame: int) -> dict:
    accept_device(spec, produced["device"])
    started = time.perf_counter()
    packet = pack(spec.name, produced["array"], produced.get("panels"))
    pack_seconds = time.perf_counter() - started
    row = {
        "frame_index": frame_index,
        "blend_frame": blend_frame,
        "status": "ok",
        "device": produced["device"],
        "render_seconds": float(produced["render_seconds"]),
        "emulate_seconds": float(produced["emulate_seconds"]),
        "pack_seconds": pack_seconds,
        "arrival_seconds": float(produced["render_seconds"]) + float(produced["emulate_seconds"]) + pack_seconds,
        "measurement_key": packet["measurement_key"],
        "regular_keys": packet["regular_keys"],
        "release_skew_s": packet["release_skew_s"],
        "polarization_in_batch": packet["polarization_in_batch"],
    }
    return row


def log_row(scene: str, method: str, spec, variant: str, row: dict) -> None:
    regular = ",".join(row["regular_keys"])
    print(
        "event=policy_arrival "
        f"scene={scene} method={method} variant={variant} frame_index={row['frame_index']} "
        f"gpu_accelerated={int(spec.gpu_accelerated)} device={row['device']} "
        f"render_seconds={row['render_seconds']:.6f} emulate_seconds={row['emulate_seconds']:.6f} "
        f"pack_seconds={row['pack_seconds']:.6f} arrival_seconds={row['arrival_seconds']:.6f} "
        f"measurement_key={row['measurement_key']} regular_keys={regular} "
        f"release_skew_s={row['release_skew_s']} polarization_in_batch={int(row['polarization_in_batch'])}",
        flush=True,
    )


def probe_scene_complexity(blend: Path, work: Path) -> dict:
    """Count what the path tracer sees. Triangles are summed per mesh object.

    A mesh datablock shared by several objects is counted once per object, because
    each object is a separate instance in the scene.
    """
    script = work / "scene_complexity.py"
    script.write_text(
        "\n".join(
            [
                "import bpy, sys",
                "path, destination = sys.argv[sys.argv.index('--') + 1:]",
                "bpy.ops.wm.open_mainfile(filepath=path)",
                "scene = bpy.context.scene",
                "meshes = [obj for obj in scene.objects if obj.type == 'MESH']",
                "lights = [obj for obj in scene.objects if obj.type == 'LIGHT']",
                "triangles = 0",
                "vertices = 0",
                "for obj in meshes:",
                "    mesh = obj.data",
                "    vertices += len(mesh.vertices)",
                "    triangles += sum(max(len(poly.vertices) - 2, 0) for poly in mesh.polygons)",
                "open(destination, 'w', encoding='utf-8').write(",
                "    'event=scene_complexity objects=%s meshes=%s lights=%s materials=%s images=%s vertices=%s triangles=%s native_res=%sx%s native_samples=%s native_denoise=%s engine=%s'",
                "    % (",
                "        len(scene.objects), len(meshes), len(lights), len(bpy.data.materials), len(bpy.data.images),",
                "        vertices, triangles, scene.render.resolution_x, scene.render.resolution_y,",
                "        scene.cycles.samples, int(scene.cycles.use_denoising), scene.render.engine,",
                "    )",
                ")",
                "print(open(destination, encoding='utf-8').read(), flush=True)",
            ]
        ),
        encoding="utf-8",
    )
    destination = work / "scene_complexity.txt"
    log_path = work / "scene_complexity.log"
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            [str(BLENDER), "-b", "--python", str(script), "--", str(blend), str(destination)],
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0 or not destination.is_file():
        tail = " ".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
        raise RuntimeError(f"event=scene_complexity_failed code={completed.returncode} tail={tail}")
    text = destination.read_text(encoding="utf-8")
    print(text, flush=True)
    fields = {}
    for token in text.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key == "event":
            continue
        fields[key] = int(value) if value.lstrip("-").isdigit() else value
    fields["triangle_definition"] = (
        "Sum over mesh objects of triangulated polygon counts. "
        "A shared mesh datablock is counted once per object."
    )
    return fields


def run_scene(scene_name: str, method_names: list[str], frame_indexes: list[int], samples: int, spp: int, timeout: float, out_dir: Path, *, replay_only: bool = False, width: int | None = None, height: int | None = None, denoise: bool = False) -> dict:
    print(
        f"event=samples_per_pixel scene={scene_name} cycles_max_samples={samples} mitsuba_spp={spp} "
        f"width={width} height={height} denoise={int(denoise)}",
        flush=True,
    )
    if samples != spp:
        raise RuntimeError(f"event=samples_mismatch cycles_max_samples={samples} mitsuba_spp={spp}")
    scene_paths = SCENES[scene_name]
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    blend = scene_paths["blend"]
    origin = int(scene_paths["frame"])
    blend_frames = [origin + index - 1 for index in frame_indexes]
    has_mitsuba = "stokes_xml" in scene_paths or "bundle" in scene_paths
    if not has_mitsuba and "mitsuba_stokes" in method_names:
        print(f"event=method_skipped scene={scene_name} method=mitsuba_stokes reason=no_mitsuba_scene", flush=True)
        method_names = [name for name in method_names if name != "mitsuba_stokes"]
    complexity = probe_scene_complexity(blend, work) if any(name not in {"imu", "mitsuba_stokes"} for name in method_names) else {}
    if any(name not in {"imu", "mitsuba_stokes"} for name in method_names):
        probe_optix(work)
    poses: list = []
    if "imu" in method_names or "coarse_polarization" in method_names:
        poses = dump_poses(blend, origin, max(frame_indexes) + 1, work / "poses.json")
    worker = EmulateWorker() if any(name in CPU_METHODS for name in method_names) else None
    mitsuba = MitsubaCache()
    ranges: dict[str, tuple[Path, list[float]]] = {}
    records = []
    steps = out_dir / "steps.jsonl"

    def cached_range(key: str, extra: list[str], start: int, end: int) -> tuple[Path, list[float]]:
        if key not in ranges:
            out = work / key
            ranges[key] = (out, render_range(blend, out, start, end, samples, extra, timeout, width=width, height=height, denoise=denoise))
        return ranges[key]

    def cycles_clock(key: str, extra: list[str], blend_frame: int, end: int | None = None) -> tuple[Path, float]:
        stop = blend_frames[-1] if end is None else end
        out, durations = cached_range(key, extra, blend_frames[0], stop)
        return out, durations[blend_frame - blend_frames[0]]

    def cycles_frame(key: str, extra: list[str], blend_frame: int, folder: str, end: int | None = None) -> tuple[np.ndarray, float]:
        out, duration = cycles_clock(key, extra, blend_frame, end)
        array, load_seconds = load_pass(out, folder, blend_frame)
        return array, duration + load_seconds

    try:
        for name in method_names:
            spec = method_by_name(name)
            frames = []
            failed = False
            pairs = [] if replay_only and name == "mitsuba_stokes" else list(zip(frame_indexes, blend_frames, strict=True))
            for frame_index, blend_frame in pairs:
                try:
                    produced = render_method(
                        name,
                        scene_name,
                        scene_paths,
                        work,
                        frame_index,
                        blend_frame,
                        blend_frames,
                        samples,
                        spp,
                        cycles_frame,
                        cycles_clock,
                        worker,
                        poses,
                        mitsuba,
                    )
                    row = finish_row(spec, produced, frame_index, blend_frame)
                except WrongDevice:
                    raise
                except subprocess.TimeoutExpired:
                    failed = True
                    print(f"event=method_incomplete scene={scene_name} method={name} reason=timeout", flush=True)
                    break
                except Exception as exc:
                    failed = True
                    print(f"event=method_incomplete scene={scene_name} method={name} reason={exc}", flush=True)
                    break
                frames.append(row)
                log_row(scene_name, name, spec, "original", row)
                with steps.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"scene": scene_name, "method": name, "variant": "original", **row_for_log(row)}) + "\n")
            device = frames[-1]["device"] if frames else spec.expected_device
            optimized: float | str = "pending"
            run_replay_here = name == "mitsuba_stokes" and (replay_only or scene_name != "kitchen1")
            if not failed and name == "mitsuba_stokes" and scene_name == "kitchen1" and not replay_only:
                optimized = kitchen1_replay_process(frame_indexes, samples, spp, timeout, work)
            elif not failed and run_replay_here:
                optimized_frames = []
                for frame_index, blend_frame in zip(frame_indexes, blend_frames, strict=True):
                    produced = render_mitsuba(scene_name, scene_paths, work, frame_index, spp, mitsuba, reuse=True)
                    row = finish_row(spec, produced, frame_index, blend_frame)
                    optimized_frames.append(row)
                    log_row(scene_name, name, spec, "optimized", row)
                log_path = work / "mitsuba_replay.log"
                log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
                records_n = log_text.count("event=graph_record")
                replays_n = log_text.count("event=graph_replay")
                print(f"event=graph_check scene={scene_name} record={records_n} replay={replays_n}", flush=True)
                if records_n != 1 or replays_n < 1:
                    raise RuntimeError(f"event=graph_check record={records_n} replay={replays_n}")
                optimized = optimized_value(scene_name, name, median_arrival(optimized_frames))
            record = method_record(spec, frames, scene=scene_name, optimized=optimized, device=device)
            if failed:
                record["original"]["status"] = "incomplete"
                record["original"].pop("median_policy_arrival_seconds", None)
            records.append(record)
    finally:
        if worker is not None:
            worker.close()
    report = scene_report(scene_name, records, samples_per_pixel=samples, width=width, height=height, denoise=denoise)
    if complexity:
        report["scene_complexity"] = complexity
    report["render_seconds_definition"] = (
        "For Cycles methods, the Cycles frame clock inside one OptiX process with persistent data, "
        "plus the time to load that frame into an array. Frame 1 includes scene load. "
        "IMU render_seconds is 0 because the image render is not part of that clock."
    )
    return report


def row_for_log(row: dict) -> dict:
    copied = dict(row)
    copied["regular_keys"] = list(row["regular_keys"])
    return copied


def render_method(name, scene_name, scene_paths, work, frame_index, blend_frame, blend_frames, samples, spp, cycles_frame, cycles_clock, worker, poses, mitsuba) -> dict:
    if name in PASS_FLAGS and name != "sequence":
        array, render_seconds = cycles_frame(name, PASS_FLAGS[name], blend_frame, PASS_DIR[name])
        device = "cuda" if name == "thermal" else "optix"
        return {"device": device, "render_seconds": render_seconds, "emulate_seconds": 0.0, "array": array}
    if name == "stereo":
        left, left_seconds = cycles_frame("stereo_left", ["--config.camera-offset", "-0.0325", "0", "0"], blend_frame, "frames")
        right, right_seconds = cycles_frame("stereo_right", ["--config.camera-offset", "0.0325", "0", "0"], blend_frame, "frames")
        return {"device": "optix", "render_seconds": left_seconds + right_seconds, "emulate_seconds": 0.0, "array": np.concatenate([left, right], axis=1)}
    if name == "coarse_polarization":
        out, duration = cycles_clock("coarse_polarization", COARSE_FLAGS, blend_frame)
        dolp, panels, filter_seconds, load_seconds = coarse_arrays(out, blend_frame, np.asarray(poses[frame_index - 1], dtype=np.float32))
        return {
            "device": "cuda",
            "render_seconds": duration + load_seconds,
            "emulate_seconds": filter_seconds,
            "array": dolp,
            "panels": panels,
        }
    if name == "spad":
        image, render_seconds = cycles_frame("spad", [], blend_frame, "frames")
        started = time.perf_counter()
        bits = spad_cuda(srgb_to_linear(image[:, :, :3]))
        return {"device": "cuda", "render_seconds": render_seconds, "emulate_seconds": time.perf_counter() - started, "array": bits}
    if name == "events":
        return render_pair_cpu(worker, "events", cycles_frame, blend_frame, blend_frames, work, linear=False)
    if name == "temporal_rgb":
        return render_pair_cpu(worker, "temporal_rgb", cycles_frame, blend_frame, blend_frames, work, linear=True)
    if name == "imu":
        started = time.perf_counter()
        payload = worker.request({"op": "imu", "poses": poses, "destination": str(work / "imu" / f"{blend_frame}.npy")})
        return {"device": "cpu", "render_seconds": 0.0, "emulate_seconds": time.perf_counter() - started, "array": np.load(payload["measurement"])}
    if name == "itof":
        rgb, rgb_seconds = cycles_frame("itof_rgb", [], blend_frame, "frames")
        depth, depth_seconds = cycles_frame("itof_depth", ["--config.include-depths", "--config.no-include-frames"], blend_frame, "depths")
        albedo = srgb_to_linear(rgb[:, :, :3]).mean(axis=2).astype(np.float32)
        depth_path = work / "itof" / f"{blend_frame}_depth.npy"
        albedo_path = work / "itof" / f"{blend_frame}_albedo.npy"
        depth_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(depth_path, np.squeeze(depth).astype(np.float32))
        np.save(albedo_path, albedo)
        started = time.perf_counter()
        payload = worker.request({"op": "itof", "depth": str(depth_path), "albedo": str(albedo_path), "destination": str(work / "itof" / f"{blend_frame}.npy")})
        return {"device": "cpu", "render_seconds": rgb_seconds + depth_seconds, "emulate_seconds": time.perf_counter() - started, "array": np.load(payload["measurement"])}
    if name == "mitsuba_stokes":
        return render_mitsuba(scene_name, scene_paths, work, frame_index, spp, mitsuba, reuse=False)
    raise KeyError(name)


def render_pair_cpu(worker, op: str, cycles_frame, blend_frame: int, blend_frames: list[int], work: Path, *, linear: bool) -> dict:
    end = blend_frames[-1] + 1
    first, first_seconds = cycles_frame(op, [], blend_frame, "frames", end=end)
    second, second_seconds = cycles_frame(op, [], blend_frame + 1, "frames", end=end)
    paths = []
    for index, image in enumerate((first, second)):
        array = srgb_to_linear(image[:, :, :3]) if linear else np.asarray(image[:, :, :3])
        path = work / op / f"{blend_frame}_{index}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
        paths.append(path)
    started = time.perf_counter()
    payload = worker.request({"op": op, "frames": [str(path) for path in paths], "fps": 30.0, "destination": str(work / op / f"{blend_frame}.npy")})
    return {
        "device": "cpu",
        "render_seconds": first_seconds + second_seconds,
        "emulate_seconds": time.perf_counter() - started,
        "array": np.load(payload["measurement"]),
    }


def kitchen1_replay_process(frame_indexes: list[int], samples: int, spp: int, timeout: float, work: Path) -> float:
    """Record kitchen1 in a fresh process.

    Loading the plain Stokes scene and the replay scene in one process leaves
    two OptiX scenes registered. The frozen kernel then copies mesh UV data
    the recorder cannot name. The child loads only the replay scene.
    """
    child_out = work / "replay_proc"
    frame_text = f"{frame_indexes[0]}-{frame_indexes[-1]}" if frame_indexes == list(range(frame_indexes[0], frame_indexes[-1] + 1)) else ",".join(str(frame) for frame in frame_indexes)
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--scene",
            "kitchen1",
            "--method",
            "mitsuba_stokes",
            "--frames",
            frame_text,
            "--max-samples",
            str(samples),
            "--mitsuba-spp",
            str(spp),
            "--timeout",
            str(timeout),
            "--out",
            str(child_out),
            "--replay-only",
        ],
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"event=kitchen1_replay_process exit={completed.returncode}")
    report = json.loads((child_out / "kitchen1" / "timing.json").read_text(encoding="utf-8"))
    row = next(item for item in report["methods"] if item["method"] == "mitsuba_stokes")
    value = row["optimized"]
    if not isinstance(value, (int, float)):
        raise RuntimeError(f"event=kitchen1_replay_process optimized={value}")
    return float(value)


def render_mitsuba(scene_name, scene_paths, work, frame_index, spp, mitsuba: MitsubaCache, *, reuse: bool) -> dict:
    started = time.perf_counter()
    if scene_name == "kitchen1":
        log_path = work / ("mitsuba_replay.log" if reuse else "mitsuba_original.log")
        array = mitsuba.render_xml(scene_paths["stokes_xml"], spp, log_path, reuse=reuse)
        finite = np.isfinite(array)
        mean = float(np.mean(array[finite])) if finite.any() else float("nan")
        print(
            f"event=mitsuba_frame scene=kitchen1 reuse={int(reuse)} frame_index={frame_index} "
            f"shape={tuple(array.shape)} finite={int(finite.sum())} mean={mean:.6g}",
            flush=True,
        )
    else:
        log_path = work / ("mitsuba_replay.log" if reuse else "mitsuba_original.log")
        exr = work / f"mitsuba_{'replay' if reuse else 'original'}_{frame_index}.exr"
        array = mitsuba.render_bundle(scene_paths, frame_index, spp, exr, log_path, reuse=reuse)
    return {"device": ensure_variant(), "render_seconds": time.perf_counter() - started, "emulate_seconds": 0.0, "array": np.asarray(array)}


def parse_frames(text: str) -> list[int]:
    if "-" in text:
        start, end = text.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(part) for part in text.split(",") if part]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", action="append", choices=sorted(SCENES), dest="scenes")
    parser.add_argument("--method", action="append", dest="methods")
    parser.add_argument("--frames", default="1-8")
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--mitsuba-spp", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--denoise", action="store_true")
    args = parser.parse_args()
    names = args.methods or [spec.name for spec in METHODS]
    unknown = [name for name in names if name not in {spec.name for spec in METHODS}]
    if unknown:
        raise SystemExit(f"unknown method {unknown}")
    frame_indexes = parse_frames(args.frames)
    args.out.mkdir(parents=True, exist_ok=True)
    for scene_name in args.scenes or list(SCENES):
        out_dir = args.out / scene_name
        out_dir.mkdir(parents=True, exist_ok=True)
        report = run_scene(
            scene_name,
            names,
            frame_indexes,
            args.max_samples,
            args.mitsuba_spp,
            args.timeout,
            out_dir,
            replay_only=args.replay_only,
            width=args.width,
            height=args.height,
            denoise=args.denoise,
        )
        timing = out_dir / "timing.json"
        timing.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        figure = draw_arrival_chart(report)
        figure_path = args.out / f"{scene_name}.png"
        figure.savefig(figure_path, dpi=140)
        print(f"event=timing_written path={timing} figure={figure_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except WrongDevice as exc:
        print(str(exc), flush=True)
        raise SystemExit(2) from exc
