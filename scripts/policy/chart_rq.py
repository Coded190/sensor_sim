"""RQ1, RQ2, and RQ3 figures. A missing cell is omitted, not drawn as zero.

PYTHONPATH=src python scripts/policy/chart_rq.py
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

from sensor_sim.policy.sensor_questions import diminishing_at  # noqa: E402

SENSORS = ("imu", "stereo", "itof", "events", "polarization")
SCENES = ("kitchen1", "diningroom", "ultramodern")
POLICIES = ("act", "diffusion")
STACK = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events")
OUT = ROOT / "reports/rss_place_t/rq_charts"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arrival = _arrival()
    for scene in SCENES:
        _rq1(scene, arrival.get(scene, {}))
        for policy in POLICIES:
            _rq2(scene, policy)
            _rq3(scene, policy)
    print(f"event=rq_charts path={OUT}", flush=True)


def _arrival() -> dict:
    path = ROOT / "reports/rss_place_t/rq1/arrival.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("scenes", {})


def _rq1(scene: str, record: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    x = np.arange(len(SENSORS))
    width = 0.36
    for offset, version in ((-width / 2, "fast"), (width / 2, "physical")):
        times = [_bar(record.get(sensor, {}).get(version, {}), "arrival_s") for sensor in SENSORS]
        fidelity = [_bar(record.get(sensor, {}).get(version, {}), "mae") for sensor in SENSORS]
        _masked_bar(axes[0], x + offset, times, width, version)
        _masked_bar(axes[1], x + offset, fidelity, width, version)
    for policy, budget in (
        ("act", record.get("budget_s", {}).get("act")),
        ("diffusion", record.get("budget_s", {}).get("diffusion")),
    ):
        if isinstance(budget, (int, float)):
            axes[0].axhline(budget, linestyle="--", linewidth=1.0, label=f"{policy} budget")
    axes[0].set_ylabel("Arrival (s)")
    axes[1].set_ylabel("Error against Mitsuba")
    for axis in axes:
        axis.set_xticks(x, SENSORS, rotation=20)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle(f"{scene}: fidelity and time")
    figure.tight_layout()
    figure.savefig(OUT / f"rq1_{scene}.png", dpi=120)
    plt.close(figure)


def _rq2(scene: str, policy: str) -> None:
    root = ROOT / "reports/rss_place_t/rq2_matrix" / policy / scene
    fast, physical = [], []
    for sensor in SENSORS:
        fast.append(_seed_stats(root / sensor / "fast"))
        physical.append(_seed_stats(root / sensor / "physical"))
    _paired(f"rq2_{scene}_{policy}.png", f"{scene} {policy}: fast versus physical", SENSORS, fast, physical)


def _rq3(scene: str, policy: str) -> None:
    root = ROOT / "reports/rss_place_t/rq3_matrix" / policy / scene
    stats = [_seed_stats(root / name) for name in STACK]
    errors = [None if item is None else item["position_mm"] for item in stats]
    increments = [None]
    for index in range(1, len(errors)):
        if errors[index] is None or errors[index - 1] is None:
            increments.append(None)
        else:
            increments.append(errors[index] - errors[index - 1])
    mark = diminishing_at(increments)
    figure, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
    _one_axis(
        axes[0],
        STACK,
        [None if item is None else item["position_mm"] for item in stats],
        [None if item is None else item["position_std"] for item in stats],
        "Position error (mm)",
    )
    axes[0].axhline(5.0, color="0.3", linewidth=1.0)
    _one_axis(
        axes[1],
        STACK,
        [None if item is None else item["success"] for item in stats],
        [None if item is None else item["success_std"] for item in stats],
        "Success (percent)",
    )
    if mark is not None:
        axes[0].axvline(mark, color="0.4", linestyle=":", label="diminishing")
        axes[0].legend(frameon=False)
    figure.suptitle(f"{scene} {policy}: sensors added one at a time")
    figure.tight_layout()
    figure.savefig(OUT / f"rq3_{scene}_{policy}.png", dpi=120)
    plt.close(figure)


def _paired(name: str, title: str, labels: tuple[str, ...], left: list, right: list) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
    x = np.arange(len(labels))
    width = 0.36
    for axis, key, std_key, ylabel, line in (
        (axes[0], "position_mm", "position_std", "Position error (mm)", 5.0),
        (axes[1], "success", "success_std", "Success (percent)", None),
    ):
        for offset, rows, label in ((-width / 2, left, "fast"), (width / 2, right, "physical")):
            heights = [np.nan if row is None else row[key] for row in rows]
            errors = [0.0 if row is None else row[std_key] for row in rows]
            axis.bar(x + offset, heights, width, yerr=errors, label=label, capsize=2)
        if line is not None:
            axis.axhline(line, color="0.3", linewidth=1.0)
        axis.set_ylabel(ylabel)
        axis.legend(frameon=False, fontsize=8)
    axes[1].set_xticks(x, labels, rotation=20)
    figure.suptitle(title + "\nChunk eval, mean of seeds, whisker is the seed standard deviation")
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=120)
    plt.close(figure)


def _one_axis(axis, labels, heights, errors, ylabel: str) -> None:
    x = np.arange(len(labels))
    axis.bar(
        x,
        [np.nan if value is None else value for value in heights],
        yerr=[0.0 if value is None else value for value in errors],
        capsize=2,
    )
    axis.set_ylabel(ylabel)
    axis.set_xticks(x, labels, rotation=20)


def _seed_stats(folder: Path) -> dict | None:
    rows = []
    if not folder.is_dir():
        return None
    for path in folder.glob("seed*/metrics.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("observation_source") == "synthetic":
            continue
        if "position_error_m" not in payload:
            continue
        rows.append(payload)
    if not rows:
        return None
    position = np.array([float(row["position_error_m"]) * 1000.0 for row in rows])
    success = np.array([float(row["success_rate"]) * 100.0 for row in rows])
    return {
        "position_mm": float(position.mean()),
        "position_std": float(position.std()),
        "success": float(success.mean()),
        "success_std": float(success.std()),
    }


def _masked_bar(axis, positions, values: list, width: float, label: str) -> None:
    heights = [np.nan if value is None else value for value in values]
    axis.bar(positions, heights, width, label=label)


def _bar(record: dict, key: str) -> float | None:
    value = record.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


if __name__ == "__main__":
    main()
