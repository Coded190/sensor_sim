"""Charts for the 3-scene, 2-policy, 3-seed matrix and the fast/physical pair.

Position error is the L2 gap, in millimetres, between the summed predicted
translation and the summed 4 cm expert approach. Lower is closer to that move.
Approach match percent is 100 * (1 - min(error_m, 0.04) / 0.04).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "reports/rss_place_t/trains_matrix/results.json"
PAIRS = ROOT / "reports/rss_place_t/rq2_matrix/pairs.json"
OUT = ROOT / "reports/rss_place_t/deliverables"
SCENES = ("kitchen1", "diningroom", "ultramodern")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(MATRIX.read_text(encoding="utf-8"))["rows"]
    _policy_bars(rows, "position_error_m", 1000.0, "Position error versus the 4 cm expert move (mm)", "matrix_position_error_mm.png", lower_better=True)
    _policy_bars(rows, "closeness_percent", 1.0, "Percent of the 4 cm expert move that was matched", "matrix_approach_match_percent.png", lower_better=False)
    _loss_curves(rows)
    if PAIRS.is_file():
        _rq2(json.loads(PAIRS.read_text(encoding="utf-8"))["rows"])
    print(f"event=matrix_charts path={OUT}", flush=True)


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def _policy_bars(rows: list[dict], key: str, scale: float, ylabel: str, filename: str, lower_better: bool) -> None:
    policies = ("act", "diffusion")
    conditions = []
    for row in rows:
        if row["condition"] not in conditions:
            conditions.append(row["condition"])
    figure, axes = plt.subplots(len(policies), len(SCENES), figsize=(14.5, 7.2), sharey=True)
    for row_index, policy in enumerate(policies):
        for column, scene in enumerate(SCENES):
            axis = axes[row_index, column]
            values = []
            for condition in conditions:
                chosen = [item for item in rows if item["policy"] == policy and item["scene"] == scene and item["condition"] == condition]
                values.append(_mean(chosen, key) * scale if chosen else np.nan)
            axis.bar(np.arange(len(conditions)), values, color="#4c78a8" if policy == "act" else "#f58518")
            axis.set_xticks(np.arange(len(conditions)), conditions, rotation=30, ha="right", fontsize=7)
            if row_index == 0:
                axis.set_title(scene)
            if column == 0:
                axis.set_ylabel(f"{policy}\n{ylabel}", fontsize=8)
    steps = int(rows[0]["steps"]) if rows else 0
    note = "Lower is closer to the expert move." if lower_better else "100 means the predicted translation matches the expert. 0 means the error is at least 4 cm."
    figure.suptitle(
        f"Mean of seeds 0, 1, and 2 after {steps} optimizer steps on one repeated expert chunk.\n{note}",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(OUT / filename, dpi=140)
    plt.close(figure)


def _loss_curves(rows: list[dict]) -> None:
    root = MATRIX.parent
    for policy, ylabel in (("act", "ACT train loss (L1 of the 8×5 action chunk)"), ("diffusion", "Diffusion train loss (MSE of the predicted noise)")):
        figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), sharey=True)
        for axis, scene in zip(axes, SCENES):
            scene_dir = root / policy / scene
            if not scene_dir.is_dir():
                continue
            for condition_dir in sorted(path for path in scene_dir.iterdir() if path.is_dir()):
                curves = []
                for seed_dir in sorted(condition_dir.glob("seed*")):
                    path = seed_dir / "loss_steps.json"
                    if path.is_file():
                        curves.append(json.loads(path.read_text(encoding="utf-8")))
                if not curves:
                    continue
                length = min(len(curve) for curve in curves)
                mean = np.mean([curve[:length] for curve in curves], axis=0)
                stride = max(length // 400, 1)
                axis.plot(np.arange(1, length + 1)[::stride], mean[::stride], label=condition_dir.name, linewidth=1.0)
            axis.set_title(scene)
            axis.set_xlabel("Optimizer step")
            axis.legend(fontsize=6)
        axes[0].set_ylabel(ylabel)
        figure.suptitle(f"{policy}: mean over seeds 0, 1, and 2. s0_rgb is the RGB baseline.", fontsize=10)
        figure.tight_layout()
        figure.savefig(OUT / f"matrix_loss_{policy}.png", dpi=140)
        plt.close(figure)


def _rq2(rows: list[dict]) -> None:
    """Grouped bars: approximation and physically grounded, per sensor, per scene and policy."""
    policies = ("act", "diffusion")
    sensors = []
    for row in rows:
        if row["sensor"] not in sensors:
            sensors.append(row["sensor"])
    figure, axes = plt.subplots(len(policies), len(SCENES), figsize=(14.5, 7.2), sharey=True)
    width = 0.36
    x = np.arange(len(sensors))
    grouped: dict[tuple, list] = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["scene"], row["sensor"], "fast")].append(row["fast_position_error_mm"])
        grouped[(row["policy"], row["scene"], row["sensor"], "physical")].append(row["physical_position_error_mm"])
    for row_index, policy in enumerate(policies):
        for column, scene in enumerate(SCENES):
            axis = axes[row_index, column]
            fast = [float(np.mean(grouped[(policy, scene, sensor, "fast")])) if grouped[(policy, scene, sensor, "fast")] else np.nan for sensor in sensors]
            physical = [float(np.mean(grouped[(policy, scene, sensor, "physical")])) if grouped[(policy, scene, sensor, "physical")] else np.nan for sensor in sensors]
            axis.bar(x - width / 2, fast, width, label="Approximation", color="#4c78a8")
            axis.bar(x + width / 2, physical, width, label="Physically grounded", color="#54a24b")
            axis.set_xticks(x, sensors, rotation=25, ha="right", fontsize=8)
            if row_index == 0:
                axis.set_title(scene)
            if column == 0:
                axis.set_ylabel(f"{policy}\nPosition error (mm)")
            if row_index == 0 and column == len(SCENES) - 1:
                axis.legend(fontsize=7)
    figure.suptitle(
        "Approximation versus physically grounded encoding.\n"
        "Y axis: position error of the predicted move versus the 4 cm expert approach, in mm. Lower is closer. Mean of seeds 0, 1, and 2.",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(OUT / "rq2_grouped_position_error_mm.png", dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
