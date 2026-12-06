"""Bar charts of the latest place_t train table.

Position error is the median, in millimetres, of the 20 noisy-state chunk
forwards. The bar is the mean of seeds 0, 1, and 2. Success is the fraction
of those forwards inside 5 mm, 15 degrees, and an open gripper.

    PYTHONPATH=src python scripts/policy/chart_place_t.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports/rss_place_t/trains/results.json"
OUT = ROOT / "reports/rss_place_t/trains/charts"


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description="Chart a place_t results.json.")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    OUT = Path(args.out)
    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    table = payload["table"]
    scenes = [name for name in ("kitchen1", "diningroom", "ultramodern") if name in table]
    conditions = []
    for scene in scenes:
        for name in table[scene]:
            if name not in conditions:
                conditions.append(name)
    OUT.mkdir(parents=True, exist_ok=True)
    _grouped(scenes, conditions, table, "position_error_m", 1000.0, "Position error (mm)", OUT / "position_error_mm.png")
    _grouped(scenes, conditions, table, "closeness_percent", 1.0, "Goal closeness (percent)", OUT / "closeness_percent.png")
    _grouped(scenes, conditions, table, "predicate_pass_percent", 1.0, "5 mm predicate (percent)", OUT / "predicate_pass_percent.png")
    _grouped(scenes, conditions, table, "loss", 1.0, "Train loss at the last step", OUT / "final_loss.png")
    _loss_curves(Path(args.results).parent, scenes)
    print(f"event=charts path={OUT}", flush=True)


def _loss_curves(train_root: Path, scenes: list[str]) -> None:
    """One figure per scene. Each trace is the mean L1 of seeds 0, 1, and 2.

    The s0_rgb trace is the baseline. Other traces are sensors added on top of RGB.
    Loss is mean absolute error of the 8 by 5 action chunk on the repeated expert.
    """
    for scene in scenes:
        scene_dir = train_root / scene
        if not scene_dir.is_dir():
            continue
        figure, axis = plt.subplots(figsize=(10.5, 4.4))
        drew = False
        for condition_dir in sorted(path for path in scene_dir.iterdir() if path.is_dir()):
            curves = []
            for seed_dir in sorted(condition_dir.glob("seed*")):
                path = seed_dir / "loss_steps.json"
                if path.is_file():
                    curves.append(json.loads(path.read_text(encoding="utf-8")))
            if not curves:
                continue
            length = min(len(curve) for curve in curves)
            stacked = np.asarray([curve[:length] for curve in curves], dtype=np.float64)
            mean = stacked.mean(axis=0)
            axis.plot(np.arange(1, length + 1), mean, label=condition_dir.name.replace("_", "+") if condition_dir.name != "s0_rgb" else "s0_rgb baseline")
            drew = True
        if not drew:
            plt.close(figure)
            continue
        axis.set_xlabel("Optimizer step")
        axis.set_ylabel("Train loss (L1 on the action chunk)")
        axis.set_title(f"{scene}: mean L1 over seeds, baseline is s0_rgb")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(OUT / f"loss_curve_{scene}.png", dpi=140)
        plt.close(figure)


def _grouped(scenes, conditions, table, key, scale, ylabel, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(conditions))
    width = 0.24
    for index, scene in enumerate(scenes):
        values = []
        for condition in conditions:
            rows = table[scene].get(condition, [])
            values.append(_mean(rows, key) * scale if rows else np.nan)
        axis.bar(x + (index - 1) * width, values, width, label=scene)
    axis.set_xticks(x, conditions, rotation=20, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_title(ylabel + ", mean of seeds 0, 1, and 2")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
