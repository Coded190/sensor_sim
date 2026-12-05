"""Figures for the reported RQ slice. Missing policy or scene panels are left blank.

The RQ1 times are the kitchen1 sensor clock in reports/rss_place_t/deliverables/runtime.json.
The policy forward is not in that clock. ACT and diffusion share the 0.05 s control step.
RQ2 is kitchen1, ACT, seed 0, closeness to a 4 cm approach.
RQ3 is the open-chunk closeness grid in the research report. Diffusion was not scored.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rss_place_t/deliverables/rq_figures"
SCENES = ("kitchen1", "diningroom", "ultramodern")
POLICIES = ("act", "diffusion")
SENSORS = ("Stereo", "Polarization", "IMU", "iToF", "Events")
BUDGET_S = 0.05
# Kitchen1 collect medians, n=40. CPU sample_chunk. Not split by sensor.
# ACT is one forward. Diffusion is eight denoising forwards.
ACT_CALL_S = 0.02194140199571848
DIFFUSION_CALL_S = 0.17517859023064375
FAST = "#4C78A8"
PHYSICAL = "#F58518"

# Seconds. Matches the rounded table: 2.8 ms, 1.40 s, 3.3 ms, 25 ms, 5 µs, 44 µs, 64 µs, 0.20 ms, 0.28 ms, 131 ms.
ARRIVAL_S = {
    "Stereo": (0.00275590131059289, 1.3983182972297072),
    "Polarization": (0.003339407965540886, 0.024943037889897823),
    "IMU": (5.168374627828598e-06, 4.371721297502518e-05),
    "iToF": (6.437767297029495e-05, 0.00020271819084882736),
    "Events": (0.0002755485475063324, 0.130586510989815),
}

# Closeness percent. Kitchen1 ACT seed 0 only.
RQ2 = {
    "Polarization": (37.9, 50.4, 12.5),
    "Stereo": (6.8, 93.4, 86.7),
    "IMU": (59.2, 65.5, 6.3),
    "iToF": (70.5, 57.8, -12.7),
    "Events": (32.3, 69.0, 36.7),
}

# Open-chunk closeness percent from the research report. RGB is the baseline.
RQ3 = {
    "kitchen1": {
        "rgb": 21.23,
        "Polarization": 34.44,
        "Stereo": 51.78,
        "IMU": 53.69,
        "iToF": 14.20,
        "Events": 32.55,
        "Stereo+IMU": 59.25,
        "note": "Stereo+IMU is +5.6 past the better of stereo and IMU.",
    },
    "diningroom": {
        "rgb": 36.02,
        "Polarization": 29.78,
        "Stereo": 21.08,
        "IMU": 18.48,
        "iToF": 38.84,
        "Events": 32.85,
        "Stereo+IMU": 35.52,
        "note": "Synthetic observations, not a room render. Stereo+IMU is +14.4 past the better single sensor, and still below RGB.",
    },
    "ultramodern": {
        "rgb": 38.38,
        "Polarization": 12.15,
        "Stereo": 19.67,
        "IMU": 30.69,
        "iToF": 27.55,
        "Events": 49.76,
        "Stereo+IMU": 22.86,
        "note": "Stereo+IMU is −7.8 past the better single sensor.",
    },
}
RQ3_SENSORS = ("Polarization", "Stereo", "IMU", "iToF", "Events", "Stereo+IMU")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _rq1_table()
    _rq1_bars()
    for scene in SCENES:
        for policy in POLICIES:
            _rq2_grouped(scene, policy)
            _rq3_bars(scene, policy)
    _rq2_delta()
    print(f"event=rq_figures path={OUT}", flush=True)


def _format_arrival(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{seconds:.2f} s"
    milliseconds = seconds * 1000.0
    if milliseconds >= 10.0:
        return f"{milliseconds:.0f} ms"
    if milliseconds >= 1.0:
        return f"{milliseconds:.1f} ms"
    if milliseconds >= 0.1:
        return f"{milliseconds:.2f} ms"
    return f"{seconds * 1e6:.0f} µs"


def _rq1_table() -> None:
    columns = [
        "Sensor",
        "Approximate\nACT",
        "Approximate\nDiffusion",
        "Physically grounded\nACT",
        "Physically grounded\nDiffusion",
    ]
    cells = []
    for sensor in SENSORS:
        fast_s, physical_s = ARRIVAL_S[sensor]
        row = [sensor]
        for sensor_s in (fast_s, physical_s):
            for call_s in (ACT_CALL_S, DIFFUSION_CALL_S):
                total = sensor_s + call_s
                mark = "✓" if total <= BUDGET_S else "✗"
                row.append(f"{mark}  {_format_arrival(total)}")
        cells.append(row)

    figure, axis = plt.subplots(figsize=(11.4, 3.6))
    axis.axis("off")
    axis.set_title("Real Time Sensor Sim Evaluation", fontsize=12, pad=8)
    table = axis.table(
        cellText=cells,
        colLabels=columns,
        loc="upper center",
        cellLoc="center",
        colWidths=[0.16, 0.20, 0.21, 0.22, 0.23],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.7)
    for (row, _column), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0.6)
        cell.set_text_props(color="black")
        if row == 0:
            cell.set_height(0.22)
            cell.set_text_props(weight="bold", color="black")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    table_box = table.get_window_extent(renderer).transformed(figure.transFigure.inverted())
    budget = figure.text(
        0.5,
        max(table_box.y0 - 0.03, 0.01),
        "Real-time budget: 0.05 s per control step\n"
        "Cell is sensor arrival plus the model call. ACT 22 ms, 1 forward. Diffusion 175 ms, 8 forwards.",
        ha="center",
        va="top",
        fontsize=10,
    )
    figure.canvas.draw()
    boxes = [axis.title.get_window_extent(renderer), table.get_window_extent(renderer), budget.get_window_extent(renderer)]
    crop = Bbox.union(boxes).padded(8)
    figure.savefig(OUT / "rq1_realtime_table.png", dpi=140, bbox_inches=crop.transformed(figure.dpi_scale_trans.inverted()))
    plt.close(figure)


def _rq1_bars() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True)
    x = np.arange(len(SENSORS))
    width = 0.36
    fast_ms = [ARRIVAL_S[name][0] * 1000.0 for name in SENSORS]
    physical_ms = [ARRIVAL_S[name][1] * 1000.0 for name in SENSORS]
    for axis, scene in zip(axes, SCENES):
        axis.bar(x - width / 2, fast_ms, width, label="Approximate", color=FAST)
        axis.bar(x + width / 2, physical_ms, width, label="Physically grounded", color=PHYSICAL)
        axis.axhline(BUDGET_S * 1000.0, color="black", linestyle="--", linewidth=1.1, label="ACT and diffusion, 50 ms")
        axis.set_yscale("log")
        axis.set_xticks(x, SENSORS, rotation=25, ha="right")
        axis.set_title(scene)
        axis.set_ylim(0.002, 4000)
        axis.grid(axis="y", which="both", linewidth=0.3, color="0.85")
    axes[0].set_ylabel("Sensor arrival (ms, log scale)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        "RQ1: arrival against the shared 20 Hz step\n"
        "Dashed line is 0.05 s for ACT and for diffusion. Bars are the kitchen1 clock, repeated for the other rooms.",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(OUT / "rq1_arrival_vs_budget.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def _rq2_grouped(scene: str, policy: str) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    if scene == "kitchen1" and policy == "act":
        x = np.arange(len(SENSORS))
        width = 0.36
        fast = [RQ2[name][0] for name in SENSORS]
        physical = [RQ2[name][1] for name in SENSORS]
        axis.bar(x - width / 2, fast, width, label="Approximate", color=FAST)
        axis.bar(x + width / 2, physical, width, label="Physically grounded", color=PHYSICAL)
        axis.set_xticks(x, SENSORS)
        axis.set_ylabel("proximity to goal position")
        axis.set_ylim(0, 100)
        axis.legend(frameon=False)
        axis.set_title("Push-T, ACT Policy Performance")
    else:
        axis.axis("off")
        axis.set_title(f"{scene} {policy}")
        axis.text(
            0.5,
            0.55,
            "Not measured.\nThe closeness pair is kitchen1, ACT, seed 0 only.",
            ha="center",
            va="center",
            fontsize=12,
        )
    figure.tight_layout()
    figure.savefig(OUT / f"rq2_{scene}_{policy}.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def _rq2_delta() -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    deltas = [RQ2[name][2] for name in SENSORS]
    colors = ["#2E7D32" if value >= 0 else "#C62828" for value in deltas]
    bars = axis.bar(SENSORS, deltas, color=colors)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Physical minus approximate (percentage points)")
    axis.set_title(
        "RQ2: physical minus approximate closeness\n"
        "kitchen1 ACT, seed 0. Mean +25.9. Not measured for diffusion or the other rooms."
    )
    for bar, value in zip(bars, deltas):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + (1.5 if value >= 0 else -3.5),
            f"{value:+.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )
    axis.set_ylim(-25, 100)
    figure.tight_layout()
    figure.savefig(OUT / "rq2_physical_minus_fast.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def _rq3_bars(scene: str, policy: str) -> None:
    figure, axis = plt.subplots(figsize=(8.6, 4.8))
    if policy != "act":
        axis.axis("off")
        axis.set_title(f"{scene} {policy}")
        axis.text(
            0.5,
            0.55,
            "Not measured.\nThe sensor grid is the ACT open-chunk run only.",
            ha="center",
            va="center",
            fontsize=12,
        )
    else:
        record = RQ3[scene]
        heights = [record[name] for name in RQ3_SENSORS]
        colors = ["#2E7D32" if value >= record["rgb"] else "#C62828" for value in heights]
        bars = axis.bar(RQ3_SENSORS, heights, color=colors)
        axis.axhline(record["rgb"], color="black", linestyle="--", linewidth=1.1, label=f"RGB baseline {record['rgb']:.1f}%")
        axis.set_ylabel("Closeness to the 4 cm approach (%)")
        axis.set_ylim(0, 80)
        axis.legend(frameon=False, loc="upper right")
        axis.set_title(f"{scene} ACT\nOpen-chunk closeness. Green is above RGB, red is below.\n{record['note']}")
        for bar, value in zip(bars, heights):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    figure.tight_layout()
    figure.savefig(OUT / f"rq3_{scene}_{policy}.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
