"""Render a closed-loop stream timeline as a Gantt chart.

    PYTHONPATH=src python scripts/policy/chart_stream_gantt.py \
      reports/rss_place_t/closed_loop/timing_remeasure/latest/timeline_kitchen1_act_fast.json

Lanes: main_loop, stereo_physical, stereo_fast, other_sensors_physical,
other_sensors_fast, policy, action_chunk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
LANES = (
    "main_loop",
    "stereo_physical",
    "stereo_fast",
    "other_sensors_physical",
    "other_sensors_fast",
    "policy",
    "action_chunk",
)


def load_intervals(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("intervals") or [])


def draw(intervals: list[dict], destination: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    lane_index = {name: index for index, name in enumerate(LANES)}
    colors = {
        "main_loop": "#9e9e9e",
        "stereo_physical": "#d62728",
        "stereo_fast": "#ff7f0e",
        "other_sensors_physical": "#1f77b4",
        "other_sensors_fast": "#17becf",
        "policy": "#2ca02c",
        "action_chunk": "#9467bd",
    }
    for row in intervals:
        lane = str(row.get("lane", "main_loop"))
        if lane not in lane_index:
            continue
        y = lane_index[lane]
        t0 = float(row["t0"])
        width = max(float(row["t1"]) - t0, 1e-6)
        ax.barh(y, width, left=t0, height=0.6, color=colors.get(lane, "#333333"), edgecolor="none")
    ax.set_yticks(range(len(LANES)))
    ax.set_yticklabels(LANES)
    ax.set_xlabel("Time (s, relative to episode start)")
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140)
    plt.close(fig)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    intervals = load_intervals(args.timeline)
    out = args.out or args.timeline.with_suffix(".png")
    path = draw(intervals, out, title=args.timeline.name)
    print(f"event=gantt_write path={path} intervals={len(intervals)}", flush=True)


if __name__ == "__main__":
    main()
