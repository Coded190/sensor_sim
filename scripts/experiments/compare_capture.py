"""Check collection parity against a reference and its repeat, one array at a time."""

import argparse
import json
from pathlib import Path

import numpy as np

from sensor_sim.utils.files import write_json

FIELDS = (
    "seed",
    "episode",
    "snapshot_id",
    "physics_step",
    "next_physics_step",
    "state",
    "action",
    "label",
    "view",
    "t_position",
    "t_yaw",
    "next_t_position",
    "next_t_yaw",
)


def trajectory(folder):
    summary = json.loads((folder / "collect_summary.json").read_text())
    rows = json.loads((folder / "transitions.json").read_text())
    if summary["kept"] != summary["wanted"] or not all(row["view_matched"] == 1 for row in rows):
        raise ValueError(f"Incomplete capture {folder}")
    return summary["episodes"], [{k: row[k] for k in FIELDS} for row in rows]


def compare(reference, folder, limits=None):
    if trajectory(reference) != trajectory(folder):
        raise ValueError(f"Episode or trajectory mismatch in {folder}")
    report = {}
    with np.load(reference / "observations.npz") as full, np.load(folder / "observations.npz") as candidate:
        if not candidate.files or (limits is None and set(full.files) != set(candidate.files)):
            raise ValueError("Repeated full capture must have identical keys")
        manifest = json.loads((folder / "collect_summary.json").read_text()).get("capture")
        if manifest and (
            sorted(candidate.files) != manifest["present"] or set(manifest["derived"]) - set(candidate.files)
        ):
            raise ValueError(f"Capture manifest mismatch in {folder}")
        for name in sorted(candidate.files):
            a, b = full[name], candidate[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"Layout changed for {name}")
            delta = np.abs(a - b)
            maximum = float(delta.max())
            mean = float(delta.mean(dtype=np.float64))
            passed = np.isfinite(maximum) and (
                limits is None or (maximum <= limits[name]["max"] and mean <= limits[name]["mean"])
            )
            report[name] = {"max": maximum, "mean": mean, "changed": int(np.count_nonzero(delta)), "pass": bool(passed)}
    return report


def summary(folder):
    rows = json.loads((folder / "transitions.json").read_text())
    elapsed = [row["physical_seconds"] + row["approximate_seconds"] for row in rows]
    episodes = len({row["episode"] for row in rows})
    return {
        "frames": len(rows),
        "episodes": episodes,
        "sensor_seconds": sum(elapsed),
        "first_sensor_seconds": elapsed[0],
        "steady_sensor_ms": float(np.median(elapsed[1:])) * 1e3,
        "policy_seconds": sum(row["policy_seconds"] for row in rows),
        "bytes_per_episode": sum((folder / name).stat().st_size for name in ("observations.npz", "transitions.json"))
        / episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("subsets", nargs="*", type=Path)
    args = parser.parse_args()
    limits = compare(args.reference, args.repeat)
    report = {
        str(args.reference): summary(args.reference),
        str(args.repeat): dict(summary(args.repeat), streams=limits),
    }
    for folder in args.subsets:
        report[str(folder)] = dict(summary(folder), streams=compare(args.reference, folder, limits))
    write_json(args.output, report, indent=2)
    if not all(item["pass"] for row in report.values() for item in row.get("streams", {}).values()):
        raise SystemExit("Differences exceed repeat variation")


if __name__ == "__main__":
    main()
