"""Experiment report from a run's collected episodes and evaluations.

Three tables, each written as JSON with a chart under ``report/charts``:

- ``latency.json``: per-sensor render and encode time (median, p95, p99) for
  the approximate and physical stacks, and the real-time gates of the streamed eval.
- ``physical_vs_approximate.json``: median final distance of the object to its goal
  when the policy runs on the physical versus the approximate sensors, plus same-view
  measurement gaps between the two stacks.
- ``sensor_gain.json``: for each sensor condition, the error reduction versus
  the RGB-only policy on the physical stack (positive means the sensor helps).

``results.py`` adds one table over every cell (``results.md``) and checks on the
demos (``dataset.json``).

A missing collect or eval is reported as null with a reason, never as zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.timing import (
    CHUNK_BUDGET_S,
    CONTROL_HZ,
    POLICY_BUDGET_S,
    STEP_BUDGET_S,
    action_steps_for_policy,
    chunk_budget_s,
    model_call_hz,
    net_forwards_per_chunk,
    observation_budget_s,
    policy_budget_s,
)
from sensor_sim.eval.evaluate import sensor_latency_map
from sensor_sim.eval.results import found_cells, write_results
from sensor_sim.eval.stats import latency_summary
from sensor_sim.runs import RunLayout
from sensor_sim.stacks import read_run_json
from sensor_sim.utils.events import event_line

LATENCY_SENSORS = ("rgb", "polarization", "stereo", "itof", "events", "imu")
GAIN_CONDITIONS = ("stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
BASELINE_CONDITION = "s0_rgb"


def _eval_position_error_median(path: Path) -> float | None:
    """Median final ||T - goal|| over view-matched episodes. Missing or mismatched gives None."""
    if not path.is_file():
        return None
    payload = read_run_json(path)
    episodes = payload.get("episodes") or []
    if not episodes or any(int(episode.get("view_matched", 0)) != 1 for episode in episodes):
        return None
    return float(np.median([float(episode["position_error_m"]) for episode in episodes]))


def _mean_gap(rows: list[dict], key: str) -> float | None:
    values = [row.get("gaps", {}).get(key) for row in rows if isinstance(row.get("gaps"), dict)]
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return float(np.mean(numbers))


def _collect_sensor_medians(collect_rows: list[dict]) -> dict:
    """Per-sensor approximate/physical medians from collect frames 2 to the end (used when eval has no replans)."""
    rows = collect_rows[1:] if len(collect_rows) > 1 else collect_rows
    buckets = {version: {name: [] for name in LATENCY_SENSORS} for version in ("approximate", "physical")}
    for row in rows:
        mapped = sensor_latency_map(row.get("sensor_seconds") or {})
        for version in ("approximate", "physical"):
            for name, value in mapped[version].items():
                buckets[version][name].append(value)
    return {
        version: {name: latency_summary(values) for name, values in buckets[version].items() if values}
        for version in buckets
    }


def _eval_replans(eval_path: Path) -> tuple[dict, list[dict]] | None:
    if not eval_path.is_file():
        return None
    payload = read_run_json(eval_path)
    replans = []
    for episode in payload.get("episodes") or []:
        replans.extend(episode.get("replans") or [])
    if not replans:
        return None
    return payload, replans[1:] if len(replans) > 1 else replans


def _eval_sensor_medians(eval_path: Path) -> dict | None:
    """Per-sensor medians from eval replan frames 2 to the end, when present."""
    found = _eval_replans(eval_path)
    if found is None:
        return None
    _payload, rows = found
    buckets = {version: {name: [] for name in LATENCY_SENSORS} for version in ("approximate", "physical")}
    for row in rows:
        mapped = row.get("per_sensor") or sensor_latency_map(row.get("sensor_seconds") or {})
        for version in ("approximate", "physical"):
            for name, value in (mapped.get(version) or {}).items():
                buckets[version][name].append(float(value))
    return {
        version: {name: latency_summary(values) for name, values in buckets[version].items() if values}
        for version in buckets
    }


def _eval_realtime_gates(eval_path: Path) -> dict | None:
    """Medians of age_s, produce_s and replan_stall_s and the two real-time gates from eval replans."""
    found = _eval_replans(eval_path)
    if found is None:
        return None
    payload, rows = found
    ages = [float(row["age_s"]) for row in rows if row.get("age_s") is not None]
    stall_values = (row.get("replan_stall_s", row.get("obs_need_to_consume_s")) for row in rows)
    stalls = [float(value) for value in stall_values if value is not None]
    produces = [float(row["produce_s"]) for row in rows if row.get("produce_s") is not None]
    if not ages and not stalls:
        return None
    policy = str(payload.get("policy") or "act")
    chunk_b = float(payload.get("chunk_budget_s", observation_budget_s(policy)))
    policy_b = float(payload.get("policy_budget_s", POLICY_BUDGET_S))
    age_med = float(np.median(ages)) if ages else None
    stall_med = float(np.median(stalls)) if stalls else None
    return {
        "age_s": latency_summary(ages) if ages else None,
        "replan_stall_s": latency_summary(stalls) if stalls else None,
        "produce_s": latency_summary(produces) if produces else None,
        "chunk_budget_s": chunk_b,
        "policy_budget_s": policy_b,
        "realtime_chunk": int(age_med is not None and age_med <= chunk_b),
        "realtime_replan": int(stall_med is not None and stall_med <= policy_b),
        "n_replans": len(rows),
    }


def latency_table(run: RunLayout, scenes: tuple[str, ...], policies: tuple[str, ...], seed: int) -> dict:
    clock = {
        "clock": "continuous_stream_same_snapshot_replan",
        "control_hz": CONTROL_HZ,
        "step_budget_s": STEP_BUDGET_S,
        "chunk_budget_s": CHUNK_BUDGET_S,
        "policy_budget_s": POLICY_BUDGET_S,
        "policy_in_clock": 0,
        **{
            policy: {
                "n_action_steps": action_steps_for_policy(policy),
                "model_call_hz": model_call_hz(policy),
                "observation_budget_s": observation_budget_s(policy),
                "chunk_budget_s": chunk_budget_s(policy),
                "policy_budget_s": policy_budget_s(),
                "net_forwards_per_chunk": net_forwards_per_chunk(policy),
            }
            for policy in policies
        },
        "definition": (
            "Per-sensor medians from the continuous same-snapshot stream. "
            "realtime_chunk = age_s <= chunk_budget_s (Ta/CONTROL_HZ). "
            "realtime_replan = replan_stall_s <= policy_budget_s (0.05 s). "
            "Bars are sensor produce times; stall is annotated separately."
        ),
        "image": "512^2 render, 128^2 policy image.",
    }
    tables = {}
    for scene in scenes:
        tables[scene] = {"policies": {}}
        path = run.episodes(scene) / "transitions.json"
        for policy in policies:
            if not path.is_file():
                tables[scene]["policies"][policy] = {"reason": "sensor_missing"}
                continue
            rows = read_run_json(path)
            matched = all(int(row.get("view_matched", 0)) == 1 for row in rows)
            eval_path = run.eval_file(scene, "physical", BASELINE_CONDITION, policy, seed)
            block = {
                "view_matched": int(matched),
                "rows": len(rows),
                "control_hz": CONTROL_HZ,
                "n_action_steps": action_steps_for_policy(policy),
                "model_call_hz": model_call_hz(policy),
                "observation_budget_s": observation_budget_s(policy),
                "chunk_budget_s": chunk_budget_s(policy),
                "policy_budget_s": policy_budget_s(),
                "net_forwards_per_chunk": net_forwards_per_chunk(policy),
                "camera_origin_m": rows[0]["view"]["camera_origin_m"] if rows else None,
                "snapshot_id": rows[0]["view"]["snapshot_id"] if rows else None,
                "definitions": rows[0].get("definitions") if rows else None,
                "approximate": latency_summary([float(row["approximate_seconds"]) for row in rows]),
                "physical": latency_summary([float(row["physical_seconds"]) for row in rows]),
                "per_sensor": _eval_sensor_medians(eval_path) or _collect_sensor_medians(rows),
                "dual_gates": _eval_realtime_gates(eval_path),
                "policy_forward": latency_summary(
                    [float(row["policy_seconds"]) for row in rows if "policy_seconds" in row]
                ),
            }
            if not matched:
                block["reason"] = "view_mismatch"
            tables[scene]["policies"][policy] = block
    return {**clock, "scenes": tables}


def physical_vs_approximate_table(
    run: RunLayout, scenes: tuple[str, ...], policies: tuple[str, ...], conditions: tuple[str, ...], seed: int
) -> dict:
    per_scene = {}
    for scene in scenes:
        per_scene[scene] = {"policies": {}}
        collect_path = run.episodes(scene) / "transitions.json"
        for policy in policies:
            if not collect_path.is_file():
                per_scene[scene]["policies"][policy] = {"reason": "sensor_missing", "conditions": {}}
                continue
            rows = read_run_json(collect_path)
            if not rows or any(int(row.get("view_matched", 0)) != 1 for row in rows):
                per_scene[scene]["policies"][policy] = {"reason": "view_mismatch", "conditions": {}}
                continue
            results = {}
            for condition in conditions:
                physical_err = _eval_position_error_median(run.eval_file(scene, "physical", condition, policy, seed))
                approximate_err = _eval_position_error_median(
                    run.eval_file(scene, "approximate", condition, policy, seed)
                )
                results[condition] = {
                    "reason": "eval_missing" if physical_err is None and approximate_err is None else "ok",
                    "physical_position_error_m": physical_err,
                    "approximate_position_error_m": approximate_err,
                    "n": 1,
                }
            per_scene[scene]["policies"][policy] = {
                "view_matched": 1,
                "gaps": {
                    key: _mean_gap(rows, key)
                    for key in (
                        "stokes_mae",
                        "pair_difference_mae",
                        "phase_mae",
                        "event_count_l1",
                        "event_packet_l1",
                        "imu_l2",
                    )
                },
                "conditions": results,
            }
    return {
        "caption": "simulated robustness. No real robot was run.",
        "definition": (
            "physical_position_error_m and approximate_position_error_m are the median final "
            "||T position - goal|| in meters over view-matched eval episodes for that scene, "
            "policy, and condition. Lower is better. Binary success is not this metric. "
            "Gaps are same-view measurement differences from the paired collect."
        ),
        "bootstrap_95": None,
        "scenes": per_scene,
    }


def sensor_gain_table(run: RunLayout, scenes: tuple[str, ...], policies: tuple[str, ...], seed: int) -> dict:
    tables = {}
    for scene in scenes:
        tables[scene] = {}
        for policy in policies:
            baseline = _eval_position_error_median(run.eval_file(scene, "physical", BASELINE_CONDITION, policy, seed))
            sensors = {}
            for condition in GAIN_CONDITIONS:
                error = _eval_position_error_median(run.eval_file(scene, "physical", condition, policy, seed))
                if baseline is None:
                    sensors[condition] = {"delta_m": None, "reason": "baseline_missing"}
                elif error is None:
                    sensors[condition] = {"delta_m": None, "reason": "eval_missing"}
                else:
                    sensors[condition] = {
                        "delta_m": float(baseline - error),
                        "error_m": error,
                        "baseline_m": baseline,
                        "reason": "ok",
                        "n": 1,
                    }
            tables[scene][policy] = sensors
    return {
        "definition": (
            "delta_m is median_error(s0_rgb) minus median_error(config) on the physical stack, "
            "same scene and policy. Error is final ||T-goal|| in meters (lower better). "
            "Positive delta means the config helps versus RGB alone. "
            "A missing eval is null and is not entered as zero."
        ),
        "conditions": [BASELINE_CONDITION, *GAIN_CONDITIONS],
        "seeds": [seed],
        "policies": list(policies),
        "scenes": tables,
    }


def write_report(config: ExperimentConfig, run: RunLayout) -> Path:
    """Write the three tables and their charts under ``<run>/report``."""
    from sensor_sim.eval.charts import write_charts

    out = run.report
    out.mkdir(parents=True, exist_ok=True)
    scenes = tuple(config.scenes)
    # Every policy that was evaluated in this run; the configured one when there is none yet.
    evaluated = {policy for scene in scenes for policy, _condition, _version in found_cells(run, scene, config.seed)}
    policies = tuple(sorted(evaluated)) or (config.policy.type,)
    latency = latency_table(run, scenes, policies, config.seed)
    physical_vs_approximate = physical_vs_approximate_table(
        run, scenes, policies, tuple(config.eval.conditions), config.seed
    )
    gain = sensor_gain_table(run, scenes, policies, config.seed)
    for name, payload in (
        ("latency.json", latency),
        ("physical_vs_approximate.json", physical_vs_approximate),
        ("sensor_gain.json", gain),
    ):
        (out / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_charts(out, latency, physical_vs_approximate, gain, policies)
    write_results(config, run)
    event_line("report_written", path=str(out))
    return out
