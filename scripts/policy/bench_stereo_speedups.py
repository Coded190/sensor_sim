"""Time stereo produce under baseline vs speed-up prototypes; classify vs free_sensor_s.

Prototypes (env flags, already wired in SensorStream / MitsubaWrist):
  SENSOR_SIM_STEREO_PARALLEL=1     thread L/R of the same version
  SENSOR_SIM_STEREO_SHARED_FILM=1  reuse rgb scene bind within a snapshot
  SENSOR_SIM_STEREO_POLICY_RES=1   render near 128^2 before policy stamp

    PYTHONPATH=src python scripts/policy/bench_stereo_speedups.py \\
      --budgets reports/rss_place_t/closed_loop/timing_remeasure/latest/budgets.json \\
      --from-log /tmp/rss_eval_baseline.log /tmp/rss_eval_parallel.log ...

Or record live medians from event=sensor_render / event=stereo_parallel lines.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rss_place_t/closed_loop/timing_remeasure/latest"

KV_RE = re.compile(r"(\w+)=([^\s]+)")
NAMES = ("fast_stereo_left", "fast_stereo_right", "stereo_left", "stereo_right")


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return 0.5 * (float(values[mid - 1]) + float(values[mid]))


def _kv(line: str) -> dict[str, str]:
    return {key: value for key, value in KV_RE.findall(line)}


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    by_name: dict[str, list[float]] = {name: [] for name in NAMES}
    parallel_pair: list[float] = []
    for line in text.splitlines():
        if "event=sensor_render" in line:
            fields = _kv(line)
            name = fields.get("name")
            if name in by_name and "seconds" in fields:
                by_name[name].append(float(fields["seconds"]))
        elif "event=stereo_parallel" in line:
            fields = _kv(line)
            if "seconds" in fields:
                parallel_pair.append(float(fields["seconds"]))
    medians = {name: _median(vals) for name, vals in by_name.items() if vals}
    # Pair wall time: parallel event if present, else sum of L+R medians per stack.
    if parallel_pair:
        medians["stereo_pair_wall_s"] = _median(parallel_pair)
    else:
        for left, right, key in (
            ("fast_stereo_left", "fast_stereo_right", "fast_stereo_pair_s"),
            ("stereo_left", "stereo_right", "physical_stereo_pair_s"),
        ):
            if left in medians and right in medians:
                medians[key] = float(medians[left]) + float(medians[right])
    return {
        "path": str(path),
        "n_by_name": {name: len(by_name[name]) for name in NAMES},
        "medians": medians,
    }


def classify_variants(budgets: dict, variants: dict[str, dict]) -> dict:
    rows = {}
    for label, parsed in variants.items():
        medians = parsed.get("medians") or {}
        # Prefer measured pair wall; else fast L+R sum.
        pair_s = medians.get("stereo_pair_wall_s")
        if pair_s is None:
            pair_s = medians.get("fast_stereo_pair_s")
        if pair_s is None and "fast_stereo_left" in medians and "fast_stereo_right" in medians:
            pair_s = float(medians["fast_stereo_left"]) + float(medians["fast_stereo_right"])
        by_policy = {}
        for policy in ("act", "diffusion", "smolvla"):
            block = budgets.get(policy) or {}
            free = block.get("free_sensor_s")
            if free is None or pair_s is None:
                by_policy[policy] = {"status": "missing"}
                continue
            by_policy[policy] = {
                "free_sensor_s": free,
                "stereo_pair_s": pair_s,
                "fits": float(pair_s) <= float(free),
                "slack_s": float(free) - float(pair_s),
            }
        rows[label] = {"medians": medians, "by_policy": by_policy, "log": parsed.get("path")}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        nargs=2,
        metavar=("LABEL", "LOG"),
        help="Repeatable: label path/to/eval.log (e.g. baseline /tmp/a.log)",
    )
    parser.add_argument("--out", type=Path, default=OUT / "stereo_speedups.json")
    args = parser.parse_args()
    budgets = json.loads(args.budgets.read_text(encoding="utf-8"))
    variants = {}
    for label, log_path in args.variant or []:
        variants[label] = parse_log(Path(log_path))
    report = {
        "created_unix": time.time(),
        "definition": "stereo pair fits when pair_wall_s <= free_sensor_s",
        "flags": {
            "baseline": {},
            "parallel": {"SENSOR_SIM_STEREO_PARALLEL": "1"},
            "shared_film": {"SENSOR_SIM_STEREO_SHARED_FILM": "1"},
            "policy_res": {"SENSOR_SIM_STEREO_POLICY_RES": "1"},
            "all_speedups": {
                "SENSOR_SIM_STEREO_PARALLEL": "1",
                "SENSOR_SIM_STEREO_SHARED_FILM": "1",
                "SENSOR_SIM_STEREO_POLICY_RES": "1",
            },
        },
        "variants": classify_variants(budgets, variants),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=stereo_speedups_write path={args.out} variants={len(variants)}", flush=True)


if __name__ == "__main__":
    main()
