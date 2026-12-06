"""Write the place_t research report from the train table, runtime, and RQ2 pair.

    PYTHONPATH=src python scripts/policy/write_research_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import os

DELIVERABLES = ROOT / "reports/rss_place_t/deliverables"
TRAINS = ROOT / "reports/rss_place_t/trains"
_CANVAS_ENV = os.environ.get("SENSOR_SIM_REPORT_CANVAS", "").strip()
CANVAS = Path(_CANVAS_ENV).expanduser() if _CANVAS_ENV else ROOT / "reports/rss_place_t/deliverables/rss-place-t-report.canvas.tsx"
SCENES = ("kitchen1", "diningroom", "ultramodern")
REALTIME_S = 0.05


def main() -> None:
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description="Write the place_t research report.")
    parser.add_argument("--trains", default=str(TRAINS))
    parser.add_argument("--pairs", default=str(ROOT / "reports/rss_place_t/rq2/pairs.json"))
    args = parser.parse_args()
    trains = Path(args.trains)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/archive/policy_helpers/chart_place_t.py"), "--results", str(trains / "results.json"), "--out", str(trains / "charts")],
        check=True,
        cwd=ROOT,
    )
    results = json.loads((trains / "results.json").read_text(encoding="utf-8"))
    runtime = json.loads((DELIVERABLES / "runtime.json").read_text(encoding="utf-8"))
    quality = json.loads((DELIVERABLES / "quality.json").read_text(encoding="utf-8"))
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    table = _means(results["table"])
    _architecture(DELIVERABLES / "architecture.png")
    _loss_panel(trains, DELIVERABLES / "loss_curves.png")
    _arrival_chart(runtime, DELIVERABLES / "arrival_fast_vs_physical.png")
    _rq2_chart(pairs, DELIVERABLES / "rq2_physical_minus_fast.png")
    report = _markdown(table, runtime, quality, pairs, trains)
    path = DELIVERABLES / "research_report.md"
    path.write_text(report, encoding="utf-8")
    _canvas(table, runtime, quality, pairs, trains)
    videos = list((DELIVERABLES / "rollouts").glob("*/*/rollout.mp4"))
    missing = []
    for scene in SCENES:
        curve = trains / "charts" / f"loss_curve_{scene}.png"
        if not curve.is_file():
            missing.append(str(curve))
        for condition in ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu"):
            video = DELIVERABLES / "rollouts" / scene / condition / "rollout.mp4"
            if not video.is_file():
                missing.append(str(video))
    if missing:
        raise SystemExit("reason=report_missing " + " ".join(missing[:8]))
    print(f"event=research_report path={path} videos={len(videos)}", flush=True)


def _means(table: dict) -> dict:
    summary = {}
    for scene in SCENES:
        summary[scene] = {}
        for condition, rows in table.get(scene, {}).items():
            summary[scene][condition] = {
                "closeness_percent": float(np.mean([row["closeness_percent"] for row in rows])),
                "predicate_pass_percent": float(np.mean([row["predicate_pass_percent"] for row in rows])),
                "position_error_mm": float(np.mean([row["position_error_m"] for row in rows]) * 1000.0),
                "loss": float(np.mean([row["loss"] for row in rows])),
                "seeds": len(rows),
                "steps": int(rows[0]["steps"]),
            }
        baseline = summary[scene]["s0_rgb"]["closeness_percent"]
        for condition, row in summary[scene].items():
            row["minus_baseline"] = row["closeness_percent"] - baseline
    return summary


def _markdown(table: dict, runtime: list[dict], quality: dict, pairs: dict, trains: Path) -> str:
    lines = [
        "# place_t research report",
        "",
        "This ACT grid uses the edited setup blends. It is 2,000 optimizer steps on one repeated expert chunk, dropout 0.1, after a 50-step kitchen1 smoke run. It is not a finished pair. A finished pair is 12,500 steps drawn from 50 episodes times 100 frames, for `s0_rgb` and `stokes`, with no plateau stop. Diffusion is not in these numbers.",
        "",
        "Entry point: `scripts/policy/write_research_report.py`.",
        "",
        "Call chain for a train: `run_closed_loop.py` → `IsaacFrankaEnv.packet` → `render_wrist_products` → `paired_from_products` → `PolicyNet.sample_chunk` → `integrate_action` → `IsaacFrankaEnv.step`.",
        "",
        "Call chain for a rollout: `render_place_rollouts.main` → `t_centers` → `hand_joints` → `arm_triangles` → `blender_place_rollout.py`.",
        "",
        "## Definitions",
        "",
        "Train loss is the mean absolute error of the predicted 8×5 action chunk against the expert chunk. The expert chunk is a 0.04 m approach.",
        "",
        "Goal closeness (percent) = `100 * (1 - min(position_error_m, 0.04) / 0.04)`. Position error is the L2 norm between the summed predicted translation and the summed expert translation, in meters. 100 means the translations match. 0 means the error is at least 4 cm. The scene number is the mean over 20 noisy-state forwards, then the mean of seeds 0, 1, and 2.",
        "",
        "The 5 mm / 15 degree / open-gripper predicate is `predicate_pass_percent`. It is the percent of those forwards that pass. It is not renamed to closeness.",
        "",
        "Real-time means the median arrival on frames 2–8 is at most 0.05 s. FPS is `1 / median`. The policy forward is outside that clock.",
        "",
        "## Sensors",
        "",
        "The RGB ResNet-18 is the baseline (`s0_rgb`). Each image sensor adds a SensorViT whose output projection starts at zero: patch embed, two self-attention layers, cross-attention from the RGB patches. IMU is a zero-init linear map from a 6-vector onto the state token. `load_rgb_weights` copies the RGB checkpoint and leaves those maps at zero.",
        "",
        "| Sensor | What the policy receives |",
        "| --- | --- |",
        "| Polarization (`stokes`) | S1, S2, S3 divided by S0, mapped into [0, 1] |",
        "| Stereo | Absolute RGB difference of the two eyes, or a 4-pixel luma shift for the fast pair |",
        "| iToF | 4-neighbor luma blur (physical) or a 1-pixel luma gradient (fast), scaled as depth |",
        "| Events | Positive count, negative count, and a row timestamp |",
        "| IMU | A 6-vector. The fast pair is the state divided by 0.05 s. The physical pair adds a 32-step bias walk. It is not a measured gyroscope on the arm. |",
        "",
        "Architecture figure: `reports/rss_place_t/deliverables/architecture.png`.",
        "",
        "## Closeness by scene",
        "",
        "Mean of seeds 0, 1, and 2. `minus_baseline` is that condition's closeness minus `s0_rgb`.",
        "",
        "| Scene | Condition | Closeness % | Minus baseline | Predicate pass % | Position error (mm) | Last-step L1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scene, conditions in table.items():
        for condition, row in conditions.items():
            lines.append(
                f"| {scene} | {condition} | {row['closeness_percent']:.2f} | {row['minus_baseline']:.2f} | "
                f"{row['predicate_pass_percent']:.2f} | {row['position_error_mm']:.2f} | {row['loss']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Loss over steps, one trace per sensor with the `s0_rgb` baseline on the same axes:",
            "",
        ]
    )
    for scene in SCENES:
        lines.append(f"- `{scene}`: `{trains}/charts/loss_curve_{scene}.png`")
    lines.extend(["", "## Runtime", "", "| Sensor | Version | Arrival (s) | FPS | Real-time |", "| --- | --- | ---: | ---: | --- |"])
    for row in runtime:
        lines.append(
            f"| {row['sensor']} | {row['version']} | {row['arrival_s']:.6g} | {row['fps']:.4g} | {'yes' if row['realtime'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"Polarization image MAE on kitchen1 frames 2–8, pixels with S0 > 1e-4, channels {', '.join(quality['channels'])}: **{quality['mae']:.4f}**. Renderer: `{quality['stokes_renderer']}`. Mitsuba was used: `{quality['mitsuba']}`. Figure: `{quality['figure']}`.",
            "",
            "## Research questions",
            "",
            "### 1. Runtime feasibility",
            "",
            "A measurement is inside an interactive 20 Hz loop when its median arrival on frames 2–8 is at most 0.05 s. The policy forward is not inside that clock.",
            "",
        ]
    )
    fast_ok = [row["sensor"] for row in runtime if row["version"] == "fast" and row["realtime"]]
    physical_ok = [row["sensor"] for row in runtime if row["version"] == "physical" and row["realtime"]]
    physical_slow = [
        f"{row['sensor']} at {row['arrival_s']:.4f} s" for row in runtime if row["version"] == "physical" and not row["realtime"]
    ]
    lines.append(
        f"Every fast version is inside 0.05 s: {', '.join(fast_ok)}. Physical versions inside 0.05 s: {', '.join(physical_ok) or 'none'}. "
        f"Physical versions outside 0.05 s: {', '.join(physical_slow) or 'none'}."
    )
    lines.extend(
        [
            "",
            "The useful balance in this slice is the fast path. Physical stereo is a Cycles two-eye render at spp 32 and 512², and it does not fit in one control step. The polarization, IMU, iToF, and event rows in `runtime.json` are timed stand-ins on the kitchen1 frames, not Mitsuba Stokes. `quality.json` records `mitsuba: false`, so the 0.390 s Stokes replay from the card is not a result of this run. The arrival chart is `reports/rss_place_t/deliverables/arrival_fast_vs_physical.png`, with a line at 0.05 s.",
            "",
            "### 2. Policy performance under realism and approximations",
            "",
            "Kitchen1, seed 0,  the same trainer. The score is physical closeness minus fast closeness, in percentage points of the 4 cm approach. This is not a real-robot gap. No physical robot was run.",
            "",
            "| Sensor | Fast closeness % | Physical closeness % | Physical minus fast |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in pairs["rows"]:
        lines.append(
            f"| {row['sensor']} | {row['fast_closeness_percent']:.2f} | {row['physical_closeness_percent']:.2f} | {row['physical_minus_fast']:.2f} |"
        )
    mean_delta = float(np.mean([row["physical_minus_fast"] for row in pairs["rows"]]))
    lines.extend(
        [
            "",
            f"Mean physical-minus-fast closeness across the five sensors: **{mean_delta:.2f}** percentage points. A positive number means the physical encoding got closer to the 4 cm expert approach than the fast encoding, on this one-batch ACT run. It does not measure the simulation-to-real gap.",
            "",
            "The proportional controller in `policy.json` adds Gaussian noise per sensor. Those success rates are not this answer.",
            "",
            "### 3. Sensor utility",
            "",
            "A sensor helps in a scene when its closeness minus the `s0_rgb` closeness is positive. The runs are RGB plus one sensor, except `stereo+imu`, which is stereo plus IMU. Its increment over stereo is listed separately. Diningroom's observation source is printed in the train log; if it is `synthetic`, that scene did not see a room photograph.",
            "",
        ]
    )
    for scene, conditions in table.items():
        helped = [name for name, row in conditions.items() if name != "s0_rgb" and row["minus_baseline"] > 0]
        hurt = [name for name, row in conditions.items() if name != "s0_rgb" and row["minus_baseline"] < 0]
        lines.append(f"- **{scene}.** Helps: {', '.join(helped) or 'none'}. Does not help: {', '.join(hurt) or 'none'}.")
        if "stereo+imu" in conditions and "stereo" in conditions and "imu" in conditions:
            better_single = max(conditions["stereo"]["closeness_percent"], conditions["imu"]["closeness_percent"])
            stack = conditions["stereo+imu"]["closeness_percent"] - better_single
            lines.append(
                f"  Diminishing returns, `stereo+imu` minus the better of stereo and IMU: {stack:.2f} percentage points."
            )
    lines.extend(
        [
            "",
            "Diningroom's observation source on this grid was `synthetic`. Kitchen1 and ultramodern were `render`. These trains did not see a wrist image that contains the Franka and the T. The rollout videos are a pose visualization of the predicted chunk inside the room blend. They are not a 500 Hz physics episode.",
            "",
            "## Rollouts",
            "",
            "Seed 0. The room blend, the Panda meshes, and a red T. The white placement sketch is not this figure.",
            "",
        ]
    )
    for scene in SCENES:
        for condition in ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu"):
            lines.append(f"- `{scene}` `{condition}`: `reports/rss_place_t/deliverables/rollouts/{scene}/{condition}/rollout.mp4`")
    lines.append("")
    return "\n".join(lines)


def _arrival_chart(runtime: list[dict], path: Path) -> None:
    """Fast and physical arrival on one axis. The line at 0.05 s is the 20 Hz step."""
    sensors = []
    for row in runtime:
        if row["sensor"] not in sensors:
            sensors.append(row["sensor"])
    figure, axis = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(sensors))
    for offset, version in ((-0.15, "fast"), (0.15, "physical")):
        values = []
        for sensor in sensors:
            match = next((row["arrival_s"] for row in runtime if row["sensor"] == sensor and row["version"] == version), np.nan)
            values.append(match)
        axis.bar(x + offset, values, 0.3, label=version)
    axis.axhline(REALTIME_S, color="black", linestyle="--", linewidth=1.0, label="0.05 s real-time")
    axis.set_xticks(x, sensors, rotation=15, ha="right")
    axis.set_ylabel("Median arrival, frames 2-8 (s)")
    axis.set_title("Fast versus physical arrival")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _rq2_chart(pairs: dict, path: Path) -> None:
    rows = pairs["rows"]
    figure, axis = plt.subplots(figsize=(8.0, 4.0))
    labels = [row["sensor"] for row in rows]
    values = [row["physical_minus_fast"] for row in rows]
    axis.bar(np.arange(len(labels)), values)
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=15, ha="right")
    axis.set_ylabel("Physical closeness minus fast closeness (percentage points)")
    axis.set_title("Kitchen1 seed 0, 4 cm approach")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _architecture(path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.2, 3.2))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 3)
    axis.axis("off")
    boxes = [
        (0.2, 1.1, "RGB\nResNet-18"),
        (2.3, 1.8, "SensorViT\nzero-init out"),
        (2.3, 0.3, "state MLP\n+ IMU linear"),
        (5.0, 1.1, "sum, then\n2-token transformer"),
        (7.6, 1.1, "chunk head\n8 x 5"),
    ]
    for x, y, text in boxes:
        axis.add_patch(plt.Rectangle((x, y), 1.8, 0.9, fill=False))
        axis.text(x + 0.9, y + 0.45, text, ha="center", va="center", fontsize=8)
    axis.annotate("", xy=(5.0, 1.55), xytext=(2.0, 1.55), arrowprops={"arrowstyle": "->"})
    axis.annotate("", xy=(5.0, 1.55), xytext=(4.1, 2.2), arrowprops={"arrowstyle": "->"})
    axis.annotate("", xy=(5.0, 1.4), xytext=(4.1, 0.8), arrowprops={"arrowstyle": "->"})
    axis.annotate("", xy=(7.6, 1.55), xytext=(6.8, 1.55), arrowprops={"arrowstyle": "->"})
    axis.set_title("place_t ACT: RGB trunk, SensorViT residual, IMU on the state token")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _loss_panel(train_root: Path, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
    for axis, scene in zip(axes, SCENES):
        scene_dir = train_root / scene
        for condition_dir in sorted(item for item in scene_dir.iterdir() if item.is_dir()):
            curves = []
            for seed_dir in sorted(condition_dir.glob("seed*")):
                file = seed_dir / "loss_steps.json"
                if file.is_file():
                    curves.append(json.loads(file.read_text(encoding="utf-8")))
            if not curves:
                continue
            length = min(len(curve) for curve in curves)
            mean = np.mean([curve[:length] for curve in curves], axis=0)
            label = "s0_rgb baseline" if condition_dir.name == "s0_rgb" else condition_dir.name
            axis.plot(np.arange(1, length + 1), mean, label=label, linewidth=1.0)
        axis.set_title(scene)
        axis.set_xlabel("Optimizer step")
    axes[0].set_ylabel("Train loss (L1)")
    axes[0].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _canvas(table: dict, runtime: list[dict], quality: dict, pairs: dict, trains: Path) -> None:
    categories = list(next(iter(table.values())))
    series = []
    for scene, conditions in table.items():
        series.append({"name": scene, "data": [round(conditions[name]["closeness_percent"], 2) for name in categories]})
    loss_series = []
    stride = 1
    for scene in SCENES:
        curves = []
        for seed in range(3):
            file = trains / scene / "s0_rgb" / f"seed{seed}" / "loss_steps.json"
            if file.is_file():
                curves.append(json.loads(file.read_text(encoding="utf-8")))
        if not curves:
            continue
        length = min(len(curve) for curve in curves)
        stride = max(length // 40, 1)
        mean = np.mean([curve[:length] for curve in curves], axis=0)[::stride]
        loss_series.append({"name": f"{scene} s0_rgb baseline", "data": [round(float(value), 5) for value in mean]})
    point_count = len(loss_series[0]["data"]) if loss_series else 0
    categories_js = json.dumps([str((index + 1) * stride) for index in range(point_count)])
    runtime_rows = [
        [row["sensor"], row["version"], f"{row['arrival_s']:.4g}", f"{row['fps']:.4g}", "yes" if row["realtime"] else "no"]
        for row in runtime
    ]
    pair_rows = [
        [row["sensor"], f"{row['fast_closeness_percent']:.2f}", f"{row['physical_closeness_percent']:.2f}", f"{row['physical_minus_fast']:.2f}"]
        for row in pairs["rows"]
    ]
    parts = [
        'import { BarChart, Card, CardBody, CardHeader, H1, H2, LineChart, Stack, Stat, Table, Text } from "cursor/canvas";',
        "",
        f"const CLOSENESS = {json.dumps(series)};",
        f"const LOSS = {json.dumps(loss_series)};",
        f"const RUNTIME = {json.dumps(runtime_rows)};",
        f"const PAIRS = {json.dumps(pair_rows)};",
        f"const LOSS_STEPS = {categories_js};",
        "",
        "export default function PlaceTReport() {",
        "  return (",
        "    <Stack gap={16}>",
        "      <H1>place_t sensor report</H1>",
        "      <Text>",
        "        Closeness is 100 times one minus the position error divided by 0.04 m, clipped at 0.",
        "        The error is the L2 gap between the summed predicted chunk and the 4 cm expert approach.",
        "        Each bar is the mean of 20 eval forwards and seeds 0, 1, and 2.",
        "        Source: reports/rss_place_t/trains_setup/results.json.",
        "      </Text>",
        f'      <Stat value="{quality["mae"]:.3f}" label="Kitchen1 polarization MAE, S0 greater than 1e-4, frames 2-8" />',
        "      <H2>Goal closeness by sensor</H2>",
        "      <Text>Y axis: goal closeness (percent of the 4 cm approach). X axis: condition. s0_rgb is the baseline. Mean of seeds 0, 1, and 2.</Text>",
        "      <BarChart categories={" + json.dumps(categories) + "} series={CLOSENESS} height={280} yMax={100} />",
        "      <H2>Baseline loss over optimizer steps</H2>",
        f"      <Text>Y axis: train loss, mean absolute error of the 8 by 5 action chunk. X axis: optimizer step. s0_rgb baseline, mean of three seeds, plotted every {stride} steps.</Text>",
        "      <LineChart categories={LOSS_STEPS} series={LOSS} height={260} beginAtZero />",
        "      <H2>Arrival on frames 2 through 8</H2>",
        '      <Table headers={["Sensor", "Version", "Arrival (s)", "FPS", "Real-time"]} rows={RUNTIME} />',
        "      <Text>Real-time means arrival at most 0.05 s. FPS is 1 divided by that median. The policy forward is outside the clock. Source: runtime.json.</Text>",
        "      <H2>Kitchen1 fast versus physical closeness</H2>",
        "      <Card>",
        '        <CardHeader>Physical closeness minus fast closeness, seed 0, percentage points of the 4 cm approach</CardHeader>',
        "        <CardBody>",
        '          <Table headers={["Sensor", "Fast %", "Physical %", "Physical minus fast"]} rows={PAIRS} />',
        "        </CardBody>",
        "      </Card>",
        "    </Stack>",
        "  );",
        "}",
        "",
    ]
    CANVAS.parent.mkdir(parents=True, exist_ok=True)
    CANVAS.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
