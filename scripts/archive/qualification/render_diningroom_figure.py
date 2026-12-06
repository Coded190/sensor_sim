"""Build the diningroom sensor-figure PNGs next to the other scene folders.

Entry point:

    /home/cmoore/visionsim/.venv/bin/python -u \\
      /home/cmoore/sensor_sim/scripts/qualification/render_diningroom_figure.py

The Cycles still is frame 521 of diningroom.blend, 512x512, 256 samples,
denoising off. A glass ball and a copper dragon sit on the table (Cube.010).
Polarization is a Mitsuba Stokes render of that same frame. Thermal is a
separate gray-body pass and can time out without deleting the other PNGs.

Call chain:

    hero render (already written by blender.render-frame)
      -> colorize depth, normals, flow, segmentation, materials
      -> tonemap diffuse, specular, transmission, emission
      -> copy the point-map preview
      -> two eye renders and ffmpeg stereo3d arcd
      -> 16-frame burst for the conventional camera and the event camera
      -> Bernoulli average for the passive single-photon camera
      -> visionsim emulate.itof decode for indirect time-of-flight
      -> equi-depth histogram for the active single-photon camera
      -> camera matrices over frames 1-600 into emulate.imu
      -> export_blend_mitsuba, patch_stokes_xml, render_stokes_xml
      -> thermal radiance, colorize-temperatures
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

VISIONSIM_PY = Path("/home/cmoore/visionsim/.venv/bin/python")
VISIONSIM = Path("/home/cmoore/visionsim/.venv/bin/visionsim")
BLENDER = Path("/home/cmoore/sensor_sim/tools/blender-4.5.9-linux-x64/blender")
SENSOR_PY = Path("/home/cmoore/sensor_sim/.venv/bin/python")
ROOT = Path("/home/cmoore/sensor_sim/reports/multimodal_frames/diningroom")
BLEND = ROOT / "props" / "scene.blend"
HERO = ROOT / "work" / "hero"
FRAME = 521
BURST_START = 514
BURST_END = 529
SAMPLES = 256
BURST_SAMPLES = 64
SENTINEL = 1e10
C_LIGHT = 299_792_458.0


def log(event: str, **fields: object) -> None:
    extra = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"event={event} {extra}".rstrip(), flush=True)


def run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None) -> None:
    log("exec", cmd=" ".join(cmd))
    subprocess.run(cmd, check=True, env=env, timeout=timeout)


def frame_file(root: Path, frame: int, suffix: str) -> Path:
    name = f"{frame % 1000:03d}{suffix}"
    nested = root / f"{frame // 1000:04d}" / name
    flat = root / name
    if nested.is_file():
        return nested
    if flat.is_file():
        return flat
    raise FileNotFoundError(f"{nested} or {flat}")


def copy_png(source: Path, destination: Path) -> None:
    image = Image.open(source)
    if image.mode != "RGB":
        image = image.convert("RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    log("png", path=destination, size=image.size)


def colorize(kind: str, source: Path, dest_dir: Path, extra: list[str]) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    run([str(VISIONSIM), f"transforms.colorize-{kind}", "--input-dir", str(source), "--output-dir", str(dest_dir), *extra])


def load_exr(path: Path) -> np.ndarray:
    from visionsim.dataset import Dataset

    image = np.asarray(Dataset.load_data(path), dtype=np.float64)
    if image.ndim == 2:
        image = image[..., None]
    return image


def tonemap(image: np.ndarray) -> tuple[np.ndarray, float]:
    finite = np.isfinite(image).all(axis=-1)
    luma = image[..., :3].mean(axis=-1)
    usable = luma[finite & (luma > 0)]
    scale = float(np.quantile(usable, 0.99)) if usable.size else 1.0
    scale = max(scale, 1e-8)
    shown = np.clip(image[..., :3] / scale, 0.0, None)
    srgb = np.where(shown <= 0.0031308, 12.92 * shown, 1.055 * np.power(np.clip(shown, 0, None), 1 / 2.4) - 0.055)
    encoded = np.clip(np.rint(np.clip(srgb, 0, 1) * 255), 0, 255).astype(np.uint8)
    if encoded.shape[-1] == 1:
        encoded = np.repeat(encoded, 3, axis=-1)
    return encoded, scale


def light_png(name: str, direct: Path | None, indirect: Path | None, single: Path | None) -> dict:
    if single is not None:
        image = load_exr(single)
        parts = "emission"
    else:
        image = np.zeros_like(load_exr(direct if direct is not None else indirect))
        parts = []
        if direct is not None:
            image = image + load_exr(direct)
            parts.append("direct")
        if indirect is not None:
            image = image + load_exr(indirect)
            parts.append("indirect")
        parts = "+".join(parts)
    encoded, scale = tonemap(image)
    Image.fromarray(encoded, mode="RGB").save(ROOT / f"{name}.png")
    log("light_png", name=name, parts=parts, scale=f"{scale:.6g}")
    return {"parts": parts, "display_scale": scale, "display": "99th percentile of the mean channel mapped to 1, then sRGB"}


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    return np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)


def turbo(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    span = max(vmax - vmin, 1e-8)
    norm = np.clip((values - vmin) / span, 0, 1)
    color = (matplotlib.colormaps["turbo"](norm)[..., :3] * 255).astype(np.uint8)
    color[~np.isfinite(values)] = 0
    return color


def depth_range(depth: np.ndarray) -> tuple[float, float]:
    valid = depth[np.isfinite(depth) & (depth < SENTINEL)]
    return float(np.quantile(valid, 0.01)), float(np.quantile(valid, 0.99))


def ground_truth() -> dict:
    colorize("depths", HERO / "depths", HERO / "color-depth", ["--cmap", "turbo", "--quantile", "0.01"])
    colorize("normals", HERO / "normals", HERO / "color-normals", [])
    colorize("flows", HERO / "flows", HERO / "color-flow", ["--direction", "forward", "--quantile", "0.01"])
    colorize("segmentations", HERO / "segmentations", HERO / "color-seg", ["--seed", "1234"])
    colorize("segmentations", HERO / "materials", HERO / "color-mat", ["--seed", "1234"])
    copy_png(frame_file(HERO / "frames", FRAME, ".png"), ROOT / "rgb.png")
    copy_png(frame_file(HERO / "color-depth", FRAME, ".png"), ROOT / "depth.png")
    copy_png(frame_file(HERO / "color-normals", FRAME, ".png"), ROOT / "normals.png")
    copy_png(frame_file(HERO / "color-flow", FRAME, ".png"), ROOT / "flow.png")
    copy_png(frame_file(HERO / "color-seg", FRAME, ".png"), ROOT / "segmentation.png")
    copy_png(frame_file(HERO / "color-mat", FRAME, ".png"), ROOT / "materials.png")
    copy_png(frame_file(HERO / "previews" / "points", FRAME, ".png"), ROOT / "points.png")
    lights = {
        "diffuse": light_png("diffuse", frame_file(HERO / "diffuse/direct", FRAME, ".exr"), frame_file(HERO / "diffuse/indirect", FRAME, ".exr"), None),
        "specular": light_png("specular", frame_file(HERO / "specular/direct", FRAME, ".exr"), frame_file(HERO / "specular/indirect", FRAME, ".exr"), None),
        "transmission": light_png("transmission", frame_file(HERO / "transmission/direct", FRAME, ".exr"), frame_file(HERO / "transmission/indirect", FRAME, ".exr"), None),
        "emission": light_png("emission", None, None, frame_file(HERO / "emission", FRAME, ".exr")),
    }
    depth = np.squeeze(load_exr(frame_file(HERO / "depths", FRAME, ".exr")))
    lo, hi = depth_range(depth)
    return {"depth_display_m": [lo, hi], "light_passes": lights}


def stereo() -> None:
    destination = ROOT / "stereo_anaglyph.png"
    if destination.is_file():
        log("skip_existing", path=destination)
        return
    eyes = {}
    for name, offset in (("left", -0.0325), ("right", 0.0325)):
        out = ROOT / "work" / f"stereo_{name}"
        run(
            [
                str(VISIONSIM),
                "blender.render-frame",
                str(BLEND),
                str(out),
                "--frame",
                str(FRAME),
                "--config.max-samples",
                str(SAMPLES),
                "--config.adaptive-threshold",
                "0",
                "--config.no-use-denoising",
                "--config.no-allow-skips",
                "--config.executable",
                str(BLENDER),
                "--config.device-type",
                "optix",
                "--config.log-dir",
                str(out / "logs"),
                "--config.camera-offset",
                str(offset),
                "0",
                "0",
            ]
        )
        eyes[name] = frame_file(out / "frames", FRAME, ".png")
    anaglyph = ROOT / "work" / "stereo_anaglyph.png"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(eyes["left"]),
            "-i",
            str(eyes["right"]),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[stacked];[stacked]stereo3d=in=sbsl:out=arcd,scale=512:512:flags=neighbor[out]",
            "-map",
            "[out]",
            "-frames:v",
            "1",
            str(anaglyph),
        ]
    )
    copy_png(anaglyph, destination)


def burst() -> Path:
    out = ROOT / "work" / "burst"
    expected = frame_file(out / "frames", BURST_START, ".png") if (out / "frames").exists() else None
    end_file = out / "frames" / f"{BURST_END // 1000:04d}" / f"{BURST_END % 1000:03d}.png"
    if expected is not None and end_file.is_file():
        log("skip_existing", path=out)
        return out
    run(
        [
            str(VISIONSIM),
            "blender.render-animation",
            str(BLEND),
            str(out),
            "--frame-start",
            str(BURST_START),
            "--frame-end",
            str(BURST_END),
            "--config.max-samples",
            str(BURST_SAMPLES),
            "--config.adaptive-threshold",
            "0",
            "--config.no-use-denoising",
            "--config.no-allow-skips",
            "--config.executable",
            str(BLENDER),
            "--config.device-type",
            "optix",
            "--config.log-dir",
            str(out / "logs"),
        ]
    )
    return out


def temporal(burst_root: Path) -> dict:
    conventional = ROOT / "work" / "conventional"
    if not (ROOT / "conventional_camera.png").is_file():
        run(
            [
                str(VISIONSIM),
                "emulate.rgb",
                "--input-dir",
                str(burst_root / "frames"),
                "--output-dir",
                str(conventional),
                "--chunk-size",
                "16",
                "--readout-std",
                "20",
                "--force",
            ]
        )
        produced = next(conventional.rglob("*.png"))
        copy_png(produced, ROOT / "conventional_camera.png")
    events = ROOT / "work" / "events"
    if not (ROOT / "events.png").is_file():
        run(
            [
                str(VISIONSIM),
                "emulate.events",
                "--input-dir",
                str(burst_root / "frames"),
                "--output-dir",
                str(events),
                "--fps",
                "50",
                "--preview-step",
                "16",
                "--only-preview",
                "--force",
            ]
        )
        preview = next(events.rglob("*.png"))
        copy_png(preview, ROOT / "events.png")
    return {
        "conventional_camera": "16 sRGB frames at 50 fps summed as one exposure, Poisson shot noise, Gaussian read noise std 20, full-well capacity equal to the chunk size, 12-bit quantization, then sRGB. Burst samples are 64, not 256.",
        "events": "v2e event camera on those 16 frames. Positive events are blue, negative events are red. Thresholds are the emulate.events defaults, 0.2 log-intensity.",
    }


def spad() -> dict:
    rgb = np.asarray(Image.open(ROOT / "rgb.png"), dtype=np.float64) / 255.0
    linear = srgb_to_linear(rgb)
    luma = 0.2126 * linear[..., 0] + 0.7152 * linear[..., 1] + 0.0722 * linear[..., 2]
    peak = float(np.quantile(luma, 0.95))
    factor = -np.log(0.5) / max(peak, 1e-8)
    rng = np.random.default_rng(7)
    probability = 1.0 - np.exp(-linear * factor)
    samples = rng.random((32, *probability.shape)) < probability
    average = samples.mean(axis=0)
    encoded = np.clip(np.rint(average * 255), 0, 255).astype(np.uint8)
    Image.fromarray(encoded, mode="RGB").save(ROOT / "spad.png")
    log("spad", factor=f"{factor:.4f}", trials=32)
    return {
        "trials": 32,
        "factor": factor,
        "factor_definition": "Chosen so the 95th percentile of Rec.709 luma has detection probability 0.5. p = 1 - exp(-factor * linear RGB).",
        "display": "Mean of 32 independent Bernoulli frames. A single trial is a binary image.",
        "seed": 7,
    }


def itof_and_active() -> dict:
    from visionsim.emulate.itof.coding import make_coding_functions, unambiguous_range
    from visionsim.emulate.itof.decoding import decode
    from visionsim.emulate.itof.simulation import simulate_measurements

    depth = np.squeeze(load_exr(frame_file(HERO / "depths", FRAME, ".exr")))
    rgb = np.asarray(Image.open(ROOT / "rgb.png"), dtype=np.float64) / 255.0
    albedo = srgb_to_linear(rgb).mean(axis=-1)
    valid = np.isfinite(depth) & (depth < SENTINEL) & (depth > 0)
    lo, hi = depth_range(depth)
    scene_max = float(np.quantile(depth[valid], 0.99))
    range_m = max(scene_max * 1.05, 1.0)
    freq = C_LIGHT / (2.0 * range_m)
    scheme = "convSin"
    n_captures = 4
    period = 1.0 / freq
    modulation, reference = make_coding_functions(scheme, n_captures, 1001)
    measurements = simulate_measurements(
        depths=depth,
        albedos=albedo,
        modulation_codes=modulation,
        reference_codes=reference,
        period=period,
        exposure_time=1.0,
        ambient_power=0.05,
        light_power=1.0,
    )
    flat = measurements.reshape(measurements.shape[0], -1)
    recovered = decode(scheme, flat, freq).reshape(depth.shape)
    recovered = np.where(valid, recovered, np.nan)
    Image.fromarray(turbo(recovered, lo, hi), mode="RGB").save(ROOT / "itof.png")
    log("itof", freq_hz=f"{freq:.3f}", unambiguous_m=f"{unambiguous_range(scheme, freq):.3f}")

    n_bins = 64
    round_trip = 2.0 * range_m / C_LIGHT
    edges = np.linspace(0.0, round_trip, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    signal_bin = np.clip(np.digitize(2.0 * np.clip(depth, 0, range_m) / C_LIGHT, edges) - 1, 0, n_bins - 1)
    falloff = np.clip(1.0 / np.maximum(depth, 0.25) ** 2, 0, 4.0)
    alpha_sig = 40.0
    alpha_bkg = 1.0
    expected = np.full(depth.shape + (n_bins,), alpha_bkg / n_bins)
    signal = alpha_sig * albedo * falloff
    expected[np.arange(depth.shape[0])[:, None], np.arange(depth.shape[1])[None, :], signal_bin] += signal
    expected = np.where(valid[..., None], expected, alpha_bkg / n_bins)
    counts = np.random.default_rng(7).poisson(expected)
    estimate = centers[counts.argmax(axis=-1)] * C_LIGHT / 2.0
    estimate = np.where(valid, estimate, np.nan)
    Image.fromarray(turbo(estimate, lo, hi), mode="RGB").save(ROOT / "active_spc.png")
    log("active_spc", bins=n_bins, range_m=f"{range_m:.3f}")
    return {
        "itof": {
            "scheme": scheme,
            "n_captures": n_captures,
            "freq_hz": freq,
            "unambiguous_range_m": unambiguous_range(scheme, freq),
            "freq_definition": "c / (2 * 1.05 * 99th percentile depth), so this room does not fold.",
            "ambient_power": 0.05,
            "light_power": 1.0,
            "display": "Decoded depth, turbo, same 1st/99th percentile ends as the ground-truth depth PNG.",
        },
        "active_spc": {
            "bins": n_bins,
            "range_m": range_m,
            "alpha_sig": alpha_sig,
            "alpha_bkg": alpha_bkg,
            "model": "One laser bounce. Photons land in the bin of the round trip 2d/c, scaled by albedo and 1/d^2 relative to 1 m, plus a uniform background. Depth is the brightest bin center. Poisson, seed 7.",
            "display": "Estimated depth, turbo, same ends as the ground-truth depth PNG.",
        },
    }


def imu() -> dict:
    pose_dir = ROOT / "work" / "imu_poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    dump = pose_dir / "dump_poses.py"
    dump.write_text(
        """
import bpy, json
from pathlib import Path
scene = bpy.context.scene
cam = scene.camera
frames = []
for frame in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    matrix = [[float(cam.matrix_world[r][c]) for c in range(4)] for r in range(4)]
    frames.append({"file_path": f"{frame:04d}.png", "transform_matrix": matrix})
payload = {
    "camera_model": "OPENCV",
    "fl_x": 1.0, "fl_y": 1.0, "cx": 256.0, "cy": 256.0, "w": 512, "h": 512,
    "frames": frames,
}
Path("/home/cmoore/sensor_sim/reports/multimodal_frames/diningroom/work/imu_poses/transforms.json").write_text(json.dumps(payload))
print(f"event=poses n={len(frames)} fps={scene.render.fps}", flush=True)
""",
        encoding="utf-8",
    )
    if not (pose_dir / "transforms.json").is_file():
        run([str(BLENDER), "--background", str(BLEND), "--python", str(dump)])
    csv_path = pose_dir / "imu.csv"
    run(
        [
            str(VISIONSIM),
            "emulate.imu",
            "--input-dir",
            str(pose_dir),
            "--output-file",
            str(csv_path),
            "--dt",
            "0.02",
            "--no-convert-coords",
            "--force",
        ]
    )
    rows = np.genfromtxt(csv_path, delimiter=",", names=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    axes[0].plot(rows["t"], rows["acc_x"], label="ax")
    axes[0].plot(rows["t"], rows["acc_y"], label="ay")
    axes[0].plot(rows["t"], rows["acc_z"], label="az")
    axes[0].set_ylabel("accelerometer (m/s^2)")
    axes[0].legend(loc="upper right", ncol=3)
    axes[1].plot(rows["t"], rows["gyro_x"], label="wx")
    axes[1].plot(rows["t"], rows["gyro_y"], label="wy")
    axes[1].plot(rows["t"], rows["gyro_z"], label="wz")
    axes[1].set_ylabel("gyroscope (rad/s)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="upper right", ncol=3)
    figure.tight_layout()
    figure.savefig(ROOT / "imu.png", dpi=120)
    plt.close(figure)
    log("imu", samples=len(rows))
    return {
        "dt_s": 0.02,
        "dt_definition": "1/50 s, the blend frame rate. One sample per animation frame, frames 1 through 600.",
        "pose_convention": "Blender camera matrix_world. emulate.imu was run with --no-convert-coords so the matrices were not treated as OpenGL.",
        "noise": "Default emulate.imu white noise and bias random walk. Seed 2147483647. Gravity (0, 0, -9.8) m/s^2.",
        "display": "Time series of the accelerometer and gyroscope readings, not an image of the room.",
    }


def polarization() -> None:
    if (ROOT / "dolp.png").is_file() and (ROOT / "aolp.png").is_file():
        log("skip_existing", path=ROOT / "dolp.png")
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/cmoore/src/mitsuba3/build/python:/home/cmoore/sensor_sim/src"
    env["DRJIT_NO_RTLD_DEEPBIND"] = "1"
    code = """
import sys
sys.path.insert(0, "/home/cmoore/sensor_sim/scripts/qualification")
from pathlib import Path
from render_multimodal_gallery import render_ultramodern_polarization
work = Path("/home/cmoore/sensor_sim/reports/multimodal_frames/diningroom/work")
blend = Path("/home/cmoore/sensor_sim/reports/multimodal_frames/diningroom/props/scene.blend")
dolp, aolp, metrics, camera = render_ultramodern_polarization(blend, work, 521)
Path("/home/cmoore/sensor_sim/reports/multimodal_frames/diningroom/work/polarization_metrics.json").write_text(__import__("json").dumps({"metrics": metrics, "camera": camera}, indent=2))
print("event=polarization_done", dolp, aolp, flush=True)
"""
    run([str(SENSOR_PY), "-c", code], env=env)
    mitsuba = ROOT / "work" / "mitsuba"
    copy_png(mitsuba / "dolp.png", ROOT / "dolp.png")
    copy_png(mitsuba / "aolp.png", ROOT / "aolp.png")


def thermal() -> str:
    destination = ROOT / "thermal.png"
    if destination.is_file():
        return "rendered"
    out = ROOT / "work" / "thermal"
    if (out / "timeout.txt").is_file():
        log("thermal_timeout_cached")
        return "timeout"
    command = [
        str(VISIONSIM),
        "blender.render-frame",
        str(BLEND),
        str(out),
        "--frame",
        str(FRAME),
        "--config.max-samples",
        str(SAMPLES),
        "--config.adaptive-threshold",
        "0",
        "--config.no-use-denoising",
        "--config.no-allow-skips",
        "--config.executable",
        str(BLENDER),
        "--config.device-type",
        "optix",
        "--config.log-dir",
        str(out / "logs"),
        "--config.include-thermal",
        "--config.no-include-frames",
        "--config.thermal.assignments",
        "/home/cmoore/visionsim/assets/thermal/diningroom.thermal.json",
        "--config.thermal.sim-time-s",
        "1",
        "--config.thermal.timestep-s",
        "0.05",
    ]
    try:
        run(command, timeout=45 * 60)
    except subprocess.TimeoutExpired:
        (out / "timeout.txt").write_text("static thermal solve exceeded 2700 s\n", encoding="utf-8")
        log("thermal_timeout")
        return "timeout"
    color = out / "radiance-colorized"
    run([str(VISIONSIM), "transforms.colorize-temperatures", "--input-dir", str(out / "thermal_radiance"), "--output-dir", str(color), "--cmap", "inferno"])
    copy_png(frame_file(color, FRAME, ".png"), destination)
    return "rendered"


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    notes = {"frame": FRAME, "blend": str(BLEND), "cycles_samples": SAMPLES, "burst_samples": BURST_SAMPLES, "denoising": False}
    notes.update(ground_truth())
    stereo()
    burst_root = burst()
    notes.update(temporal(burst_root))
    notes["spad"] = spad()
    notes.update(itof_and_active())
    notes["imu"] = imu()
    polarization()
    notes["thermal_status"] = thermal()
    (ROOT / "metrics.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    missing = [name for name in ("rgb.png", "depth.png", "normals.png", "flow.png", "segmentation.png", "materials.png", "diffuse.png", "specular.png", "transmission.png", "emission.png", "points.png", "stereo_anaglyph.png", "spad.png", "itof.png", "active_spc.png", "conventional_camera.png", "events.png", "imu.png", "dolp.png", "aolp.png") if not (ROOT / name).is_file()]
    log("figure_done", missing=",".join(missing) or "none", thermal=notes["thermal_status"])
    if missing:
        raise SystemExit(f"missing {missing}")


if __name__ == "__main__":
    main()
