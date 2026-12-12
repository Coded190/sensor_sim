"""Does each policy's hand go where the T is? Reads a finished run's eval files.

    uv run python scripts/experiments/follow_check.py RUN_DIR

Per cell: episodes in which the hand came down to the T's height, the slope of
the hand's world x against the T's (1 follows the T, 0 ignores it; kitchen1's
crossbar lies along world x), and the median sideways miss. The first
kitchen1 grid had slope 0.00: every ACT and Diffusion policy flew one path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def follow(episodes: list[dict]) -> dict:
    arrivals = [item["arrival"] for item in episodes if item.get("arrival")]
    out = {"episodes": len(episodes), "arrived": len(arrivals), "slope": None, "lateral_mm": None}
    if arrivals:
        out["lateral_mm"] = float(np.median([abs(item["lateral_m"]) for item in arrivals]) * 1e3)
    if len(arrivals) >= 3:
        t_x, hand_x = (np.array([item[key][0] for item in arrivals]) for key in ("t_m", "pinch_m"))
        out["slope"] = float(np.polyfit(t_x, hand_x, 1)[0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    for path in sorted((args.run_dir / "eval").glob("*/*/*/*/seed*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        episodes = record["episodes"]
        result = follow(episodes)
        coverage = [round(item["coverage"], 2) for item in episodes]
        print(
            f"event=follow policy={record['policy']} condition={record['condition']} version={record['version']} "
            f"arrived={result['arrived']}/{result['episodes']} slope={result['slope']} "
            f"lateral_mm={result['lateral_mm']} success={sum(item['success'] for item in episodes)} coverage={coverage}"
        )


if __name__ == "__main__":
    main()
