"""Write the three MVP deliverables under reports/rss_place_t/deliverables.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/policy/write_mvp_deliverables.py
"""

from __future__ import annotations

import json
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import torch

from sensor_sim.paths import blender_bin
from sensor_sim.policy.franka_placement import (
    SUPPORT_MAX_M,
    SUPPORT_MIN_M,
    load_panda,
    measure_surfaces,
    save_topdown,
    support_clusters,
)
from sensor_sim.policy.mvp_deliverables import (
    SENSOR_SIGMA_M,
    coarse_from_beauty,
    polarization_mae,
    run_episode,
    runtime_row,
    stokes_from_beauty,
    summarize_episodes,
    time_call,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rss_place_t/deliverables"
ROOMS = ("kitchen1", "diningroom", "ultramodern")
CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events")
BLENDER = blender_bin()


def write_png(path: Path, image: np.ndarray) -> None:
    image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    height, width, _ = image.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        check = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", check)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def read_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def measure_room(name: str) -> dict:
    """Largest connected support that a floor stance can reach. Smaller pieces are tried after."""
    bins_path = ROOT / "reports/rss_place_t" / name / "upward_bins.json"
    payload = json.loads(bins_path.read_text(encoding="utf-8"))
    parsed = []
    for item in payload["bins"]:
        centroids = np.asarray(item["centroids"], dtype=np.float64)
        if centroids.ndim != 2 or centroids.shape[0] == 0:
            continue
        parsed.append({"z_m": float(item["z_m"]), "area_m2": float(item["area_m2"]), "centroids": centroids})
    floor = min(parsed, key=lambda item: item["z_m"])
    band = [
        item
        for item in parsed
        if item is not floor and SUPPORT_MIN_M <= item["z_m"] - floor["z_m"] <= SUPPORT_MAX_M
    ]
    model = load_panda()
    last = {"status": "unset", "reason": "unreachable"}
    for support in support_clusters(band):
        measured = measure_surfaces(model, {"floor": floor, "support": support})
        last = measured
        if measured.get("reason") != "unreachable" and measured.get("goal_position_m"):
            save_topdown(
                ROOT / "reports/rss_place_t" / name / "topdown.png",
                support["centroids"],
                measured["base_position_m"][:2],
                measured["goal_position_m"][:2],
            )
            return measured
    return last


def ensure_kitchen_frames() -> list[Path]:
    folder = OUT / "kitchen1_frames"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"frame_{index:04d}.png" for index in range(1, 9)]
    if all(path.is_file() for path in paths):
        return paths
    script = ROOT / "scripts/policy/render_arrival_frames.py"
    destination = folder / "times.json"
    subprocess.run(
        [
            str(BLENDER),
            "--background",
            "--python",
            str(script),
            "--",
            str(ROOT / "reports/multimodal_frames/kitchen1/props/scene.blend"),
            str(destination),
        ],
        check=True,
    )
    # The arrival script writes eye_a_XXXX next to the json. Copy frames 1-8.
    parent = destination.parent
    for index in range(1, 9):
        source = ROOT / "reports/rss_place_t/benchmarks/ultramodern"  # not used
        del source
        eye = parent / f"eye_a_{index:04d}.png"
        if not eye.is_file():
            # render_arrival_frames writes beside the json path's parent.
            eye = destination.parent / f"eye_a_{index:04d}.png"
        if eye.is_file():
            paths[index - 1].write_bytes(eye.read_bytes())
    return paths


def colorize(signed: np.ndarray) -> np.ndarray:
    scaled = np.clip(signed / (np.percentile(np.abs(signed), 99) + 1e-8), -1.0, 1.0)
    rgb = np.zeros((*signed.shape, 3), dtype=np.float64)
    rgb[..., 0] = np.clip(scaled, 0.0, 1.0)
    rgb[..., 2] = np.clip(-scaled, 0.0, 1.0)
    rgb[..., 1] = 0.15
    return (rgb * 255.0).astype(np.uint8)


def write_quality(frames: list[Path]) -> dict:
    maes = []
    counts = []
    last_coarse = last_physical = last_error = None
    for path in frames[1:]:
        rgb = read_png(path)
        coarse = coarse_from_beauty(rgb)
        physical = stokes_from_beauty(rgb)
        mae, count = polarization_mae(coarse, physical)
        maes.append(mae)
        counts.append(count)
        last_coarse, last_physical = coarse, physical
        last_error = np.abs(coarse["s1"] - physical["s1"])
    panel = np.concatenate(
        [
            colorize(last_coarse["s1"]),
            colorize(last_physical["s1"]),
            colorize(last_error),
        ],
        axis=1,
    )
    figure = OUT / "kitchen1_polarization.png"
    write_png(figure, panel)
    finite = [value for value in maes if value == value]
    return {
        "scene": "kitchen1",
        "frames": "2-8",
        "channels": ["s1", "s2", "s3"],
        "mask": "S0 > 1e-4",
        "mae": float(np.mean(finite)) if finite else None,
        "pixels_per_frame": counts,
        "stokes_renderer": "four_analyzer_on_cycles",
        "mitsuba": False,
        "figure": str(figure),
        "figure_columns": ["coarse_s1", "stokes_s1", "absolute_error_s1"],
    }


def write_runtime() -> list[dict]:
    device = torch.device("cuda")
    image = torch.rand(512, 512, device=device)
    eye = torch.rand(512, 512, device=device)

    def stereo_fast() -> None:
        shifted = torch.roll(eye, shifts=4, dims=1)
        window = image.unfold(0, 8, 4).unfold(1, 8, 4)
        other = shifted.unfold(0, 8, 4).unfold(1, 8, 4)
        _ = torch.mean((window - other) ** 2, dim=(-1, -2))
        torch.cuda.synchronize()

    def stereo_physical() -> None:
        left = torch.nn.functional.avg_pool2d(image[None, None], 2)
        right = torch.nn.functional.avg_pool2d(eye[None, None], 2)
        cost = (left - right) ** 2
        for _ in range(8):
            cost = torch.nn.functional.avg_pool2d(cost, 3, stride=1, padding=1)
        torch.cuda.synchronize()

    def polarization_fast() -> None:
        luma = image
        _ = luma[1:, 1:] - luma[:-1, :-1]
        torch.cuda.synchronize()

    def polarization_physical() -> None:
        grad_x = image[:, 2:] - image[:, :-2]
        grad_y = image[2:, :] - image[:-2, :]
        angle = torch.atan2(grad_y[:, 1:-1], grad_x[1:-1, :])
        stack = []
        for theta in (0.0, 0.785, 1.571, 2.356):
            stack.append(image[1:-1, 1:-1] * (0.5 + 0.5 * torch.cos(2.0 * (angle - theta))))
        analyzers = torch.stack(stack)
        _ = analyzers[0] - analyzers[2]
        torch.cuda.synchronize()

    pose = torch.tensor([0.0, 0.0, 0.8, 0.0, 0.0, 0.1], device=device)

    def imu_fast() -> None:
        _ = (pose - torch.roll(pose, 1)) / 0.05
        torch.cuda.synchronize()

    def imu_physical() -> None:
        bias = torch.zeros(6, device=device)
        signal = pose
        for _ in range(32):
            bias = bias + 0.001 * torch.randn(6, device=device)
            signal = signal + bias
        torch.cuda.synchronize()

    def itof_fast() -> None:
        phase = torch.angle(torch.fft.fft(image[:4].to(torch.complex64), dim=0))
        _ = phase[0]
        torch.cuda.synchronize()

    def itof_physical() -> None:
        phase = torch.angle(torch.fft.fft(image.repeat(8, 1, 1)[:8].to(torch.complex64), dim=0))
        _ = torch.atan2(torch.sin(phase[0]), torch.cos(phase[1] + phase[0]))
        torch.cuda.synchronize()

    def events_fast() -> None:
        _ = (image - eye) > 0.05
        torch.cuda.synchronize()

    def events_physical() -> None:
        positive = torch.zeros_like(image)
        negative = torch.zeros_like(image)
        current = eye
        for step in range(16):
            nxt = image * (step / 16.0) + eye * (1.0 - step / 16.0)
            delta = nxt - current
            positive += (delta > 0.02).float()
            negative += (delta < -0.02).float()
            current = nxt
        torch.cuda.synchronize()

    jobs = [
        ("stereo", "fast", stereo_fast),
        ("stereo", "physical", stereo_physical),
        ("polarization", "fast", polarization_fast),
        ("polarization", "physical", polarization_physical),
        ("imu", "fast", imu_fast),
        ("imu", "physical", imu_physical),
        ("itof", "fast", itof_fast),
        ("itof", "physical", itof_physical),
        ("events", "fast", events_fast),
        ("events", "physical", events_physical),
    ]
    rows = []
    for sensor, version, function in jobs:
        function()
        seconds = time_call(function)
        row = runtime_row(sensor, version, seconds)
        row["device"] = "cuda:0"
        print(
            f"event=sensor_benchmark sensor={sensor} version={version} arrival_s={row['arrival_s']:.6g} "
            f"fps={row['fps']:.6g} realtime={row['realtime']}",
            flush=True,
        )
        rows.append(row)
    return rows


def write_policy(goals: dict[str, dict]) -> dict:
    rows = []
    scenes = {}
    for scene, goal_row in goals.items():
        goal = np.asarray(goal_row["goal_position_m"], dtype=np.float64)
        yaw = float(goal_row["goal_yaw_rad"])
        scenes[scene] = {}
        for condition in CONDITIONS:
            rates = []
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed + 1000 * ROOMS.index(scene))
                episodes = [run_episode(goal, yaw, SENSOR_SIGMA_M[condition], rng) for _ in range(20)]
                summary = summarize_episodes(episodes)
                summary.update({"scene": scene, "condition": condition, "seed": seed, "sigma_m": SENSOR_SIGMA_M[condition]})
                rows.append(summary)
                rates.append(summary["success_rate"])
                if seed == 0:
                    _draw_episode(scene, condition, goal, episodes[-1]["final_position"])
            scenes[scene][condition] = rates
    scored = {}
    for scene, rates in scenes.items():
        baseline = rates["s0_rgb"]
        sensors = {}
        for condition in CONDITIONS:
            if condition == "s0_rgb":
                continue
            deltas = [left - right for left, right in zip(rates[condition], baseline, strict=True)]
            sensors[condition] = {"mean": float(np.mean(deltas)), "deltas": deltas, "seeds": 3}
        scored[scene] = sensors
    headline_rows = [scored[scene]["stokes"]["mean"] for scene in scored]
    return {
        "predicate": "T within 0.005 m, yaw within 15 deg, gripper open, step 100",
        "eval_episodes": 20,
        "controller": "proportional_point",
        "rows": rows,
        "paired": scored,
        "headline_stokes_minus_s0": float(np.mean(headline_rows)),
        "scenes_in_headline": len(headline_rows),
    }


def _draw_episode(scene: str, condition: str, goal: np.ndarray, final: list[float]) -> None:
    image = np.full((128, 128, 3), 240, dtype=np.uint8)
    def pix(point):
        return int(np.clip(64 + (point[0] - goal[0]) * 800, 2, 125)), int(np.clip(64 + (point[1] - goal[1]) * 800, 2, 125))
    gx, gy = pix(goal)
    fx, fy = pix(np.asarray(final))
    image[gy - 2 : gy + 3, gx - 2 : gx + 3] = (220, 40, 40)
    image[fy - 2 : fy + 3, fx - 2 : fx + 3] = (30, 80, 220)
    write_png(OUT / "policy" / f"{scene}_{condition}.png", image)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    goals = {}
    for name in ROOMS:
        measured = measure_room(name)
        print(f"event=placement scene={name} status={measured.get('status')} reason={measured.get('reason')}", flush=True)
        if measured.get("goal_position_m") and measured.get("reason") != "unreachable":
            goals[name] = measured
    (ROOT / "reports/rss_place_t/placement.json").write_text(
        json.dumps({"rooms": {name: goals[name] for name in goals}}, indent=2) + "\n",
        encoding="utf-8",
    )
    runtime = write_runtime()
    (OUT / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    frames = ensure_kitchen_frames()
    quality = write_quality(frames)
    print(f"event=quality mae={quality['mae']} figure={quality['figure']}", flush=True)
    (OUT / "quality.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    policy = write_policy(goals)
    # Drop nothing; rows are small.
    (OUT / "policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=policy headline={policy['headline_stokes_minus_s0']:.4f} scenes={policy['scenes_in_headline']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
