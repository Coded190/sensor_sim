"""Time a persistent VisionSIM loop and a Stokes-only coarse filter.

Outputs land in dataset/qualification/polarization_fps/. The comparison grid in
dataset/qualification/polarization_cornell_stress/ is left untouched.

Steady-state frames per second is 1 / median(Cycles frame time of frames 2-8).
The Cycles ``Time:`` value is the frame time when it resets each frame. When it
keeps climbing, the frame time is the difference between consecutive Finished lines.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from PIL import Image

from scripts.qualification.compare_polarization_cornell_stress import (
    COPPER_ETA_RGB,
    COPPER_K_RGB,
    _obj_bounds,
    material_masks,
    normal_incidence_reflectance,
)
from scripts.qualification.compare_polarization_probe import (
    BLENDER,
    REC709,
    VISIONSIM,
    _camera,
    _load_exr,
    _percentile_scale,
    _srgb,
    rec709,
)
from sensor_sim.film.sfp_scene import ball_center
from sensor_sim.polarization.enfeldt import apply_dominant_mirror, apply_dominant_mirror_stokes

ROOT = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_fps")
STRESS = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_cornell_stress")
REFERENCE_PROCESS_SECONDS = 3.681
RESOLUTION_GATE_SECONDS = 0.1
FUSE_GATE_SECONDS = 0.005
FRAME_COUNT = 8
FRAME_TOKEN = "0000/008.exr"
STRESS_FRAME = "0000/001.exr"
TIME_PATTERN = re.compile(r"Time:(\d+):(\d+(?:\.\d+)?)")


def cycles_clock_seconds(log_text: str) -> list[tuple[bool, float]]:
    """Every Cycles ``Time:`` in the log, in seconds, flagged when the line is Finished."""
    clocks = []
    for line in log_text.splitlines():
        match = TIME_PATTERN.search(line)
        if match is None:
            continue
        clocks.append(("Finished" in line, int(match.group(1)) * 60.0 + float(match.group(2))))
    return clocks


def frame_durations(clocks: list[tuple[bool, float]]) -> tuple[list[float], str]:
    """Per-frame seconds and whether the Cycles clock reset or accumulated.

    A decrease anywhere in the log means the clock restarted, so each Finished
    value is that frame. A clock that never decreases is accumulated, and the
    frame time is the difference between consecutive Finished values.
    """
    finished = [seconds for is_finished, seconds in clocks if is_finished]
    times = [seconds for _is_finished, seconds in clocks]
    decreasing = any(times[index] + 1e-9 < times[index - 1] for index in range(1, len(times)))
    if decreasing or len(finished) < 2:
        return finished, "reset"
    durations = [finished[0]]
    durations.extend(finished[index] - finished[index - 1] for index in range(1, len(finished)))
    return durations, "accumulated"


def steady_state(durations: list[float]) -> dict[str, float | int]:
    """Frame 1 is startup. The reported frame is the median of frames 2 through 8."""
    later = durations[1:]
    median = float(statistics.median(later))
    return {
        "frame_count": len(durations),
        "frame_1_seconds": float(durations[0]),
        "median_frames_2_to_8_seconds": median,
        "steady_state_frames_per_second": 1.0 / median,
    }


def render_animation(output: Path, *, samples: int, resolution: int, denoise: bool, blend: Path | None = None) -> dict:
    """Eight frames in one VisionSIM process. A fresh directory blocks allow_skips."""
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    command = [
        "uv", "run", "--project", str(VISIONSIM), "visionsim", "blender.render-animation",
        str(STRESS / "probe.blend" if blend is None else blend), str(output),
        "--frame-start", "1", "--frame-end", str(FRAME_COUNT),
        "--config.width", str(resolution), "--config.height", str(resolution),
        "--config.include-diffuse-pass", "--config.include-specular-pass",
        "--config.include-transmission-pass", "--config.include-emission-pass",
        "--config.transmission-pass.exr-codec", "ZIP", "--config.transmission-pass.bit-depth", "32",
        "--config.emission-pass.exr-codec", "ZIP", "--config.emission-pass.bit-depth", "32",
        "--config.diffuse-pass.exr-codec", "ZIP", "--config.diffuse-pass.bit-depth", "32",
        "--config.specular-pass.exr-codec", "ZIP", "--config.specular-pass.bit-depth", "32",
        "--config.frames.file-format", "OPEN_EXR", "--config.frames.bit-depth", "32", "--config.frames.exr-codec", "ZIP",
        "--config.include-normals", "--config.include-points",
        "--config.normals.bit-depth", "32", "--config.normals.exr-codec", "ZIP", "--config.normals.no-preview",
        "--config.points.bit-depth", "32", "--config.points.exr-codec", "ZIP", "--config.points.no-preview",
        "--config.max-samples", str(samples), "--config.adaptive-threshold", "0.01",
        "--config.device-type", "optix",
        "--config.executable", str(BLENDER),
        "--config.log-dir", str(output / "logs"),
        "--config.timeout", "180",
    ]
    command.append("--config.use-denoising" if denoise else "--config.no-use-denoising")
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    print(f"fps.render samples={samples} resolution={resolution} denoise={int(denoise)} blend={command[6]} output={output}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(VISIONSIM), env=environment, check=False, capture_output=True, text=True)
    wall = time.perf_counter() - started
    log_path = output / "logs" / "job000" / "stdout.log"
    log_text = log_path.read_text() if log_path.exists() else ""
    if completed.returncode != 0:
        tail = (log_text or completed.stderr)[-2000:]
        raise RuntimeError(f"VisionSIM exited {completed.returncode} for {output}\n{tail}")
    clocks = cycles_clock_seconds(log_text)
    durations, clock_mode = frame_durations(clocks)
    finished_clocks = [seconds for is_finished, seconds in clocks if is_finished]
    if len(durations) != FRAME_COUNT:
        raise RuntimeError(f"{log_path} has {len(durations)} Finished clocks, expected {FRAME_COUNT}")
    summary = steady_state(durations)
    summary.update(
        {
            "samples": samples,
            "resolution": resolution,
            "denoising": denoise,
            "cycles_clock_mode": clock_mode,
            "cycles_clock_seconds": finished_clocks,
            "frame_seconds": durations,
            "process_wall_seconds": wall,
            "log": str(log_path),
        }
    )
    print(
        "fps.steady "
        f"samples={samples} resolution={resolution} denoise={int(denoise)} "
        f"frame1={summary['frame_1_seconds']:.4f} "
        f"median={summary['median_frames_2_to_8_seconds']:.4f} "
        f"fps={summary['steady_state_frames_per_second']:.3f} "
        f"wall={wall:.3f} clock={clock_mode}",
        flush=True,
    )
    return summary


def _pass_paths(visionsim_dir: Path, frame: str) -> dict[str, Path]:
    return {
        "diffuse_direct": visionsim_dir / "diffuse/direct" / frame,
        "diffuse_indirect": visionsim_dir / "diffuse/indirect" / frame,
        "diffuse_color": visionsim_dir / "diffuse/color" / frame,
        "specular_direct": visionsim_dir / "specular/direct" / frame,
        "specular_indirect": visionsim_dir / "specular/indirect" / frame,
        "specular_color": visionsim_dir / "specular/color" / frame,
        "frames": visionsim_dir / "frames" / frame,
        "normals": visionsim_dir / "normals" / frame,
        "points": visionsim_dir / "points" / frame,
    }


def load_passes(visionsim_dir: Path, frame: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Nine EXR reads. The returned seconds are the sum of the individual reads."""
    reads = {}
    images = {}
    for name, path in _pass_paths(visionsim_dir, frame).items():
        started = time.perf_counter()
        images[name] = _load_exr(path)
        reads[name] = time.perf_counter() - started
    return images, reads


def copper_inputs(images: dict[str, np.ndarray], c2w: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    """Same dragon mask and copper R0 as the stress comparison."""
    diffuse = (images["diffuse_direct"] + images["diffuse_indirect"]) * images["diffuse_color"]
    direct = images["specular_direct"] * images["specular_color"]
    indirect = images["specular_indirect"] * images["specular_color"]
    combined = images["frames"]
    dragon_low, dragon_high = _obj_bounds(STRESS / "meshes" / "dragon.obj")
    on_dragon, _on_ball = material_masks(images["points"], ball_center(), dragon_low, dragon_high)
    copper_r0 = float(np.dot(normal_incidence_reflectance(COPPER_ETA_RGB, COPPER_K_RGB), REC709))
    reflectance = np.where(on_dragon, copper_r0, 0.0).astype(np.float32)
    return {
        "diffuse": torch.from_numpy(np.ascontiguousarray(diffuse)).to(device),
        "glossy_direct": torch.from_numpy(np.ascontiguousarray(direct)).to(device),
        "glossy_indirect": torch.from_numpy(np.ascontiguousarray(indirect)).to(device),
        "emission": torch.from_numpy(np.ascontiguousarray(combined - (diffuse + direct + indirect))).to(device),
        "normal_camera": torch.from_numpy(np.ascontiguousarray(images["normals"])).to(device),
        "position_world": torch.from_numpy(np.ascontiguousarray(images["points"])).to(device),
        "c2w": torch.from_numpy(c2w).to(device=device, dtype=torch.float32),
        "ior": 1.5,
        "metalness": torch.from_numpy(on_dragon.astype(np.float32)).to(device),
        "r0": torch.from_numpy(reflectance).to(device),
    }


def relative_peak_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    peak = float(reference.detach().abs().max())
    difference = float((reference - candidate).detach().abs().max())
    if peak == 0.0:
        return difference
    return difference / peak


def cuda_seconds(function, repeats: int = 20) -> float:
    """Mean CUDA-event seconds after a warmup. Inputs are already on the device."""
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        function()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats / 1000.0


def time_filters(device: torch.device) -> dict:
    """EXR path versus GPU-resident path on the saved copper-dragon frame."""
    visionsim_dir = STRESS / "visionsim"
    started = time.perf_counter()
    images, reads = load_passes(visionsim_dir, STRESS_FRAME)
    read_seconds = time.perf_counter() - started
    c2w = _camera(visionsim_dir / "frames" / "transforms.db")
    inputs = copper_inputs(images, c2w, device)
    torch.cuda.synchronize()

    def full_call():
        return apply_dominant_mirror(**inputs)

    def stokes_call():
        return apply_dominant_mirror_stokes(**inputs)

    with torch.inference_mode():
        full = full_call()
        slim = stokes_call()
        torch.cuda.synchronize()
        errors = {name: relative_peak_error(full[name], slim[name]) for name in ("s0", "s1", "s2")}
        if max(errors.values()) > 1e-5:
            raise RuntimeError(f"Stokes-only filter disagrees with the full filter: {errors}")
        full_seconds = cuda_seconds(full_call)
        stokes_seconds = cuda_seconds(stokes_call)
        compiled_seconds = None
        if stokes_seconds > FUSE_GATE_SECONDS:
            compiled = torch.compile(apply_dominant_mirror_stokes)
            compiled_seconds = cuda_seconds(lambda: compiled(**inputs))
            compiled_result = compiled(**inputs)
            torch.cuda.synchronize()
            compiled_errors = {name: relative_peak_error(full[name], compiled_result[name]) for name in ("s0", "s1", "s2")}
            if max(compiled_errors.values()) > 1e-4:
                raise RuntimeError(f"Compiled Stokes filter disagrees with the full filter: {compiled_errors}")
    exr_then_filter = read_seconds + full_seconds
    clocks = [
        {
            "name": "exr_reads",
            "includes": "Nine copper-dragon EXR reads (diffuse direct, indirect, color; specular direct, indirect, color; combined; normals; points). No filter.",
            "seconds": read_seconds,
            "per_file_seconds": reads,
        },
        {
            "name": "exr_then_full_filter",
            "includes": "The nine EXR reads plus one GPU-resident apply_dominant_mirror CUDA-event time. The CUDA event does not include the read.",
            "seconds": exr_then_filter,
        },
        {
            "name": "gpu_resident_full_filter",
            "includes": "apply_dominant_mirror CUDA event after warmup. Tensors are already on the GPU. This includes the four analyzer images and the diagnostic maps.",
            "seconds": full_seconds,
        },
        {
            "name": "gpu_resident_stokes_only",
            "includes": "apply_dominant_mirror_stokes CUDA event after warmup. Tensors are already on the GPU. Returns S0, S1, S2, DoLP, and AoLP only.",
            "seconds": stokes_seconds,
        },
    ]
    if compiled_seconds is not None:
        clocks.append(
            {
                "name": "gpu_resident_stokes_only_compiled",
                "includes": "torch.compile of apply_dominant_mirror_stokes, timed with CUDA events after a warmup. Added because the eager batched call was above 5 ms at 512x512.",
                "seconds": compiled_seconds,
            }
        )
    print(
        "fps.filter "
        f"exr_reads={read_seconds:.4f} full={full_seconds:.4f} stokes={stokes_seconds:.4f} "
        f"compiled={compiled_seconds} "
        f"s0={errors['s0']:.3e} s1={errors['s1']:.3e} s2={errors['s2']:.3e}",
        flush=True,
    )
    return {"clocks": clocks, "relative_peak_error": errors, "compiled": compiled_seconds is not None}


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def write_previews(runs: list[dict], exposure: float) -> None:
    """Frame 8 sRGB previews. Combined and S0 share the 256-sample luma exposure."""
    for run in runs:
        images, _reads = load_passes(Path(run["output"]), FRAME_TOKEN)
        c2w = _camera(Path(run["output"]) / "frames" / "transforms.db")
        device = torch.device("cuda")
        inputs = copper_inputs(images, c2w, device)
        with torch.inference_mode():
            result = apply_dominant_mirror_stokes(**inputs)
        s0 = result["s0"].detach().float().cpu().numpy()
        dolp = result["dolp"].detach().float().cpu().numpy()
        preview = ROOT / "previews" / run["name"]
        save_png(preview / "combined.png", _srgb(images["frames"] / exposure))
        save_png(preview / "s0.png", _srgb(s0 / exposure))
        dolp_gray = np.clip(dolp, 0.0, 1.0)
        save_png(preview / "dolp.png", np.repeat(dolp_gray[..., None], 3, axis=-1))
        print(f"fps.preview name={run['name']} exposure={exposure:.6f} dir={preview}", flush=True)


def clock_entry(name: str, includes: str, seconds: float, **extra) -> dict:
    entry = {"name": name, "includes": includes, "seconds": seconds}
    entry.update(extra)
    return entry


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    runs = []
    for samples in (256, 64, 16, 4, 1):
        output = ROOT / "renders" / f"spp_{samples}"
        summary = render_animation(output, samples=samples, resolution=512, denoise=True)
        summary["name"] = f"spp_{samples}"
        summary["output"] = str(output)
        runs.append(summary)
    output = ROOT / "renders" / "spp_1_no_denoise"
    summary = render_animation(output, samples=1, resolution=512, denoise=False)
    summary["name"] = "spp_1_no_denoise"
    summary["output"] = str(output)
    runs.append(summary)

    lowest = next(run for run in runs if run["name"] == "spp_1")
    resolution_gate = {
        "threshold_seconds": RESOLUTION_GATE_SECONDS,
        "definition": "10 frames/s reporting line. A 256x256 run is added only when the 512 steady-state frame at 1 sample, denoising on, is still above this line.",
        "compared_run": "spp_1",
        "median_frames_2_to_8_seconds": lowest["median_frames_2_to_8_seconds"],
        "ran_256": False,
    }
    if lowest["median_frames_2_to_8_seconds"] > RESOLUTION_GATE_SECONDS:
        output = ROOT / "renders" / "res256_spp_1"
        gated = render_animation(output, samples=1, resolution=256, denoise=True)
        gated["name"] = "res256_spp_1"
        gated["output"] = str(output)
        runs.append(gated)
        resolution_gate["ran_256"] = True

    reference = next(run for run in runs if run["name"] == "spp_256")
    reference_images, _reads = load_passes(Path(reference["output"]), FRAME_TOKEN)
    exposure = _percentile_scale([rec709(reference_images["frames"])])
    write_previews(runs, exposure)
    filters = time_filters(device)

    clocks = []
    steady = {}
    for run in runs:
        label = run["name"]
        clocks.append(
            clock_entry(
                f"{label}_frame_1",
                "Cycles Time on Finished for frame 1 in one persistent process. Includes kernel load and scene setup when the clock starts at the first frame.",
                run["frame_1_seconds"],
                samples=run["samples"],
                resolution=run["resolution"],
                denoising=run["denoising"],
                cycles_clock_mode=run["cycles_clock_mode"],
            )
        )
        clocks.append(
            clock_entry(
                f"{label}_median_frames_2_to_8",
                "Median of Cycles per-frame times for frames 2 through 8. This is the steady-state frame time. Frames per second is 1 divided by this median.",
                run["median_frames_2_to_8_seconds"],
                samples=run["samples"],
                resolution=run["resolution"],
                denoising=run["denoising"],
                frames_per_second=run["steady_state_frames_per_second"],
                frame_seconds=run["frame_seconds"],
            )
        )
        clocks.append(
            clock_entry(
                f"{label}_process_wall",
                "Wall clock of one visionsim blender.render-animation process covering all 8 frames, including Blender launch and shutdown.",
                run["process_wall_seconds"],
            )
        )
        if run["resolution"] == 512:
            steady[label] = run["steady_state_frames_per_second"]
    clocks.extend(filters["clocks"])
    report = {
        "output_dir": str(ROOT),
        "steady_state_frames_per_second": steady,
        "steady_state_definition": "1 / median(Cycles per-frame seconds of frames 2-8). Frame 1 is reported separately because it includes startup.",
        "one_process_per_frame_wall_seconds": REFERENCE_PROCESS_SECONDS,
        "one_process_per_frame_definition": "Previously measured wall clock of one VisionSIM process rendering one 512x512, 256-sample copper-dragon frame.",
        "exposure_scale": exposure,
        "exposure_definition": "99th percentile of Rec.709 luma (0.2126 R + 0.7152 G + 0.0722 B) of the linear combined EXR of frame 8 at 256 samples and 512x512. Combined and S0 previews divide by this scale before the sRGB transfer. DoLP is clipped to [0, 1] with no exposure.",
        "resolution_gate": resolution_gate,
        "stokes_relative_peak_error": filters["relative_peak_error"],
        "stokes_error_definition": "max |S_full - S_stokes| / max |S_full| on the saved copper-dragon tensors, for S0, S1, and S2.",
        "clocks": clocks,
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"fps.report path={ROOT / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
