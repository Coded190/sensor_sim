"""One table over every evaluated cell, with intervals, paired comparisons and fault flags.

``write_results`` puts ``results.json``, ``results.csv`` and ``results.md`` in
``<run>/report`` and the charts of ``results_charts.py`` in ``report/charts``.

- Success has a 95 % Wilson interval. Coverage is the main score: with few
  episodes it separates cells better than a yes/no score at a threshold.
- Comparisons are paired: every cell runs the same eval seeds, so a difference
  is taken per start pose, then averaged, with a 95 % bootstrap interval.
- The intervals cover the choice of start poses only. They do not cover the
  training seed, which needs several trained models per cell.
- Flags mark cells to look at. They are rules of thumb, not verdicts.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sensor_sim.config import ExperimentConfig
from sensor_sim.eval.stats import bootstrap_interval, wilson_interval
from sensor_sim.runs import RunLayout
from sensor_sim.stacks import read_run_json
from sensor_sim.training.log import LOG_NAME, finite, read_log
from sensor_sim.utils.events import event_line

BASELINE = "s0_rgb"
# Flag thresholds.
COLLAPSED_VARIATION = 0.02  # an untrained ACT stem measured 0.21; the collapsed one 0.01
IGNORED_MM = 0.2  # swapping this input moves the action by less; a collapsed ACT measured 0.0, a working one 4.9
OVERFIT_RATIO = 2.0
YAW_BIAS_MRAD = 1.5  # per step in the push; about 5 deg over 55 steps
GRADIENT_SPIKE = 50.0
STILL_IMPROVING = 0.9
NOT_PUSHED_SHARE = 0.3
NOT_PUSHED = ("never_touched", "touched_not_pushed", "lost_contact")
CSV_FIELDS = (
    "policy", "condition", "version", "episodes", "successes", "success_low", "success_high",
    "coverage_median", "coverage_mean", "coverage_low", "coverage_high", "position_mm", "yaw_deg",
    "heldout_xy_mm", "heldout_yaw_mrad", "train_xy_mm", "final_loss", "train_steps", "train_seconds",
    "parameters", "outcomes", "flags",
)  # fmt: skip


def _json(path: Path) -> dict:
    try:
        return read_run_json(path)
    except (OSError, ValueError):
        return {}


def _xy(block: dict) -> float | None:
    error = (block.get("all") or {}).get("mae")
    return None if not error else round((error["x_mm"] + error["y_mm"]) / 2, 4)


def training_summary(folder: Path) -> dict:
    """The end of training, read from ``metrics.json`` and ``train_log.jsonl`` in a checkpoint folder."""
    metrics = _json(folder / "metrics.json")
    log = read_log(folder / LOG_NAME)
    train = [row for row in log if row["kind"] == "train"]
    probes = [row for row in log if row["kind"] == "probe"]
    last = probes[-1] if probes else {}
    held = last.get("heldout") or {}
    return {
        "metrics": metrics,
        "train": train,
        "probes": probes,
        "train_xy_mm": _xy(last.get("train") or {}),
        "heldout_xy_mm": _xy(held),
        "heldout_yaw_mrad": ((held.get("all") or {}).get("mae") or {}).get("yaw_mrad"),
        "final_loss": train[-1].get("loss") if train else metrics.get("loss"),
    }


def flags(summary: dict, outcomes: Counter, episodes: int) -> list[str]:
    found = []
    train, probes = summary["train"], summary["probes"]
    if not train:
        found.append("no_training_log")
    if any(isinstance(row.get(key), str) for row in train for key in ("loss", "grad_norm")):
        found.append("loss_not_finite")
    norms = [row["grad_norm"] for row in train if isinstance(row.get("grad_norm"), float)]
    peaks = [row["grad_norm_max"] for row in train[len(train) // 10 :] if isinstance(row.get("grad_norm_max"), float)]
    if norms and peaks and max(peaks) > GRADIENT_SPIKE * float(np.median(norms)):
        found.append("gradient_spike")
    if probes:
        last = probes[-1]
        block = last.get("heldout") or last.get("train") or {}
        for name, value in (block.get("stem_variation") or {}).items():
            if value < COLLAPSED_VARIATION:
                found.append(f"stem_collapsed:{name}")
        for name, change in (block.get("sensitivity") or {}).items():
            if change["xy_mm"] < IGNORED_MM and change["yaw_mrad"] < IGNORED_MM:
                found.append(f"ignores:{name}")
        bias = ((block.get("push") or {}).get("bias") or {}).get("yaw_mrad")
        if bias is not None and abs(bias) > YAW_BIAS_MRAD:
            found.append(f"yaw_bias:{bias:+.1f}mrad")
        if summary["heldout_xy_mm"] and summary["train_xy_mm"]:
            if summary["heldout_xy_mm"] > OVERFIT_RATIO * summary["train_xy_mm"]:
                found.append("overfit")
        held = [(row["step"], _xy(row.get("heldout") or {})) for row in probes]
        held = [(step, value) for step, value in held if value is not None]
        if len(held) >= 5:
            earlier = [value for step, value in held if step <= 0.75 * held[-1][0]][-1]
            if held[-1][1] < STILL_IMPROVING * earlier:
                found.append("still_improving")
    if episodes and sum(outcomes[name] for name in NOT_PUSHED) >= NOT_PUSHED_SHARE * episodes:
        found.append("often_not_pushed")
    return found


def cell_result(
    run: RunLayout,
    scene: str,
    policy: str,
    condition: str,
    version: str,
    seed: int | str,
    checkpoint: int | str | None = None,
) -> dict | None:
    """Scores of ``seed<seed>.json``. ``checkpoint`` names the checkpoint when its key differs from the eval's."""
    record = _json(run.eval_file(scene, version, condition, policy, seed))
    episodes = record.get("episodes") or []
    if not episodes:
        return None
    starts = [str(row.get("seed")) for row in episodes]
    identified = any(start != "None" for start in starts)
    if identified and ("None" in starts or len(set(starts)) != len(starts)):
        raise ValueError(f"Missing or duplicate start in {scene}/{policy}/{version}/{condition}/seed{seed}")
    provenance = record.get("provenance") or {}
    source = (provenance.get("source") or {}).get("scene", {})
    target = (provenance.get("target") or {}).get("scene", {})
    study = record.get("study", {})
    challenge = target.get("challenge") or study.get("challenge", "")
    follow = _json(run.root / "follow-up.json")
    if follow.get("material", {}).get("type") == "pplastic" and follow.get("provenance") == provenance.get("target"):
        challenge = "polarizing-camouflage"
    successes = sum(int(episode["success"]) for episode in episodes)
    coverage = np.array([float(episode.get("coverage", np.nan)) for episode in episodes])
    low, high = wilson_interval(successes, len(episodes))
    cover_low, cover_high = bootstrap_interval(coverage, seed=0)
    outcomes = Counter(str(episode.get("outcome", "unknown")) for episode in episodes)
    summary = training_summary(
        run.checkpoint(scene, version, condition, policy, seed if checkpoint is None else checkpoint) / "final"
    )
    metrics = summary["metrics"]
    train_seed = int(str(seed).split("-")[0])
    if record.get("sensor_version", version) != version and "-on_" not in str(seed):
        raise ValueError(f"Unexpected sensor transfer for {seed}")
    if (
        study.get("train_seed", train_seed) != train_seed
        or metrics.get("hyperparameters", {}).get("seed", train_seed) != train_seed
    ):
        raise ValueError(f"Training seed mismatch for {seed}")
    return {
        "train_seed": train_seed,
        "source_room": source.get("room", scene),
        "target_room": target.get("room", str(seed).partition("-room_")[2].split("-")[0] or scene),
        "scenario": challenge or "nominal",
        "dataset_sha256": (metrics.get("dataset") or {}).get("sha256"),
        "training_semantics": metrics.get("training_semantics", "legacy"),
        "policy": policy,
        "condition": condition,
        "version": version,
        "episodes": len(episodes),
        "successes": successes,
        "success_low": low,
        "success_high": high,
        "coverage_median": float(np.median(coverage)),
        "coverage_mean": float(np.mean(coverage)),
        "coverage_low": cover_low,
        "coverage_high": cover_high,
        "position_mm": 1e3 * float(np.median([episode["position_error_m"] for episode in episodes])),
        "yaw_deg": float(np.median([episode.get("yaw_error_deg", np.nan) for episode in episodes])),
        "outcomes": dict(outcomes),
        "flags": flags(summary, outcomes, len(episodes)),
        "train_xy_mm": summary["train_xy_mm"],
        "heldout_xy_mm": summary["heldout_xy_mm"],
        "heldout_yaw_mrad": summary["heldout_yaw_mrad"],
        "final_loss": summary["final_loss"],
        "train_steps": metrics.get("steps"),
        "train_seconds": metrics.get("train_seconds"),
        "parameters": metrics.get("parameters"),
        "sensitivity": ((metrics.get("probe") or {}).get("heldout") or {}).get("sensitivity"),
        "source_sha256": (provenance.get("source") or {}).get("scene_sha256"),
        "target_sha256": (provenance.get("target") or {}).get("scene_sha256"),
        "split": metrics.get("split"),
        "split_sha256": (metrics.get("split") or {}).get("sha256"),
        "coverage_by_seed": {start: float(value) for start, value in zip(starts, coverage, strict=True) if identified},
    }


def found_cells(run: RunLayout, scene: str, seed: int) -> list[tuple[str, str, str]]:
    """(policy, condition, version) of every eval file of this scene and seed."""
    base = run.root / "eval" / scene
    files = sorted(base.glob(f"*/*/*/seed{seed}.json"))
    return [(path.parts[-2], path.parts[-3], path.parts[-4]) for path in files]


def paired(first: dict, second: dict, *, intervention: str = "") -> dict | None:
    """Mean coverage of ``first`` minus ``second`` over the start poses both ran."""
    if first["coverage_by_seed"].keys() != second["coverage_by_seed"].keys():
        raise ValueError("Unpaired evaluation starts")
    match = ["train_seed", "source_room", "source_sha256", "dataset_sha256", "training_semantics"]
    if intervention not in ("room", "camouflage"):
        match.extend(["target_room", "target_sha256", "scenario"])
    if intervention == "samples" and first.get("split") and second.get("split"):
        subset, full = first["split"], second["split"]
        if (
            subset["validation"] != full["validation"]
            or not subset["training"]
            or subset["training"] != full["training"][: len(subset["training"])]
        ):
            raise ValueError("Unmatched sample subset")
    else:
        match.append("split_sha256")
    for key in match:
        if first.get(key) != second.get(key):
            raise ValueError(f"Unmatched {key} in comparison")
    seeds = sorted(first["coverage_by_seed"])
    if not seeds:
        return None
    change = np.array([first["coverage_by_seed"][s] - second["coverage_by_seed"][s] for s in seeds])
    low, high = bootstrap_interval(change, seed=0)
    return {"coverage_change": float(change.mean()), "low": low, "high": high, "n": len(seeds)}


def comparisons(cells: list[dict]) -> dict[str, list[dict]]:
    table = {(cell["policy"], cell["condition"], cell["version"]): cell for cell in cells}
    result: dict[str, list[dict]] = {"gain_over_rgb": [], "physical_minus_approximate": [], "all_minus_best_single": []}
    for (policy, condition, version), cell in table.items():
        base = table.get((policy, BASELINE, version))
        if base is not None and condition != BASELINE:
            result["gain_over_rgb"].append(
                {"policy": policy, "condition": condition, "version": version, **(paired(cell, base) or {})}
            )
        approximate = table.get((policy, condition, "approximate"))
        if version == "physical" and approximate is not None:
            result["physical_minus_approximate"].append(
                {"policy": policy, "condition": condition, **(paired(cell, approximate) or {})}
            )
        if condition == "all":
            singles = [
                other
                for (p, c, v), other in table.items()
                if p == policy and v == version and c in ("stokes", "stereo", "imu", "itof", "events")
            ]
            if singles:
                # The best of several noisy cells looks better than it is, so this comparison leans against "all".
                best = max(singles, key=lambda item: item["coverage_mean"])
                result["all_minus_best_single"].append(
                    {"policy": policy, "version": version, "best": best["condition"], **(paired(cell, best) or {})}
                )
    return result


def _text(value, digits: int = 1) -> str:
    return "–" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.{digits}f}"


def _change(row: dict) -> str:
    if "coverage_change" not in row:
        return "no shared start poses"
    return f"{100 * row['coverage_change']:+.0f} ({100 * row['low']:+.0f} to {100 * row['high']:+.0f})"


def markdown(scene: str, cells: list[dict], compared: dict, dataset: dict | None) -> str:
    lines = [
        f"# Results: {scene}",
        "",
        f"Training seed {cells[0]['train_seed']} · {cells[0]['scenario']} · {cells[0]['source_room']} → {cells[0]['target_room']}",
        "",
        "Success and coverage have 95 % intervals over the eval start poses. They do not include the spread",
        "between training seeds. Success needs 80 % coverage. Held-out error is the xy action error on demos",
        "that were not trained on; use it to find faults, not to rank policies.",
        "",
        "| Policy | Sensors | Version | Success | Median coverage % | Mean coverage % (95 %) | Position mm | Yaw ° | Held-out xy mm | Outcomes | Flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cell in cells:
        outcomes = ", ".join(f"{count} {name}" for name, count in sorted(cell["outcomes"].items(), key=lambda i: -i[1]))
        lines.append(
            f"| {cell['policy']} | {cell['condition']} | {cell['version']} "
            f"| {cell['successes']}/{cell['episodes']} ({100 * cell['success_low']:.0f}–{100 * cell['success_high']:.0f} %) "
            f"| {_text(100 * cell['coverage_median'], 0)} "
            f"| {_text(100 * cell['coverage_mean'], 0)} ({_text(100 * cell['coverage_low'], 0)}–{_text(100 * cell['coverage_high'], 0)}) "
            f"| {_text(cell['position_mm'])} | {_text(cell['yaw_deg'])} | {_text(cell['heldout_xy_mm'], 2)} "
            f"| {outcomes} | {', '.join(cell['flags']) or 'none'} |"
        )
    titles = {
        "gain_over_rgb": "Change in mean coverage against RGB alone, same policy and version (percentage points)",
        "physical_minus_approximate": "Physical minus approximate sensors (percentage points)",
        "all_minus_best_single": "All sensors minus the best single added sensor (percentage points)",
    }
    total = sum(len(compared[key]) for key in titles)
    if total:
        lines += [
            "",
            f"The tables below make {total} comparisons. If no sensor made any difference, about {0.05 * total:.0f} of the",
            "95 % intervals would still exclude 0. Read one such interval as a lead to test again, not as a result.",
            "The best single sensor is picked by its score on these same episodes, so the last table is biased",
            "against using all sensors.",
        ]
    for key, title in titles.items():
        if not compared[key]:
            continue
        lines += ["", f"## {title}", "", "| Policy | Comparison | Change (95 %) |", "|---|---|---|"]
        for row in compared[key]:
            parts = [row.get("condition"), row.get("version"), f"best: {row['best']}" if "best" in row else None]
            lines.append(f"| {row['policy']} | {', '.join(part for part in parts if part)} | {_change(row)} |")
    if dataset:
        lines += ["", "## Demos", "", f"{dataset['episodes']} episodes, {dataset['rows']} steps, "
                  f"{dataset['shoved_steps']} shoved steps, {len(dataset['review'])} motion outliers to review."]  # fmt: skip
        lines += [
            "",
            "Standardized RMSE compares the inputs as the policies read them: 0 is identical, 1.41 unrelated.",
            "",
        ]
        lines += [
            "| Input | Approximate–physical RMSE | Approximate spread | Physical spread | Standardized RMSE |",
            "|---|---|---|---|---|",
        ]
        for name, gap in dataset["approximate_vs_physical"].items():
            spreads = f"{gap['approximate_std']:.3g} | {gap['physical_std']:.3g}"
            lines.append(f"| {name} | {gap['rmse']:.3g} | {spreads} | {gap['standardized_rmse']:.2f} |")
        broken = [
            f"{name}: {item['non_finite_values']} non-finite values, {item['constant_frames']} constant frames, "
            f"{item['repeated_frames']} repeated frames"
            for name, item in dataset["inputs"].items()
            if item["non_finite_values"] or item["constant_frames"] or item["repeated_frames"]
        ]
        lines += (
            [
                "",
                "Inputs to check (events are empty on the first step of an episode):",
                "",
                *(f"- {item}" for item in broken),
            ]
            if broken
            else []
        )
    return "\n".join(lines) + "\n"


def cell_line(
    run: RunLayout,
    scene: str,
    policy: str,
    condition: str,
    version: str,
    seed: int | str,
    checkpoint: int | str | None = None,
) -> str:
    """One ``event=grid_cell`` line for the driver's log."""
    cell = cell_result(run, scene, policy, condition, version, seed, checkpoint)
    if cell is None:
        return f"event=grid_cell policy={policy} condition={condition} version={version} key={seed} result=missing"
    outcomes = ",".join(f"{name}:{count}" for name, count in sorted(cell["outcomes"].items()))
    return (
        f"event=grid_cell policy={policy} condition={condition} version={version} key={seed} "
        f"success={cell['successes']}/{cell['episodes']} coverage_median={cell['coverage_median']:.3f} "
        f"position_mm={cell['position_mm']:.1f} yaw_deg={cell['yaw_deg']:.1f} "
        f"heldout_xy_mm={_text(cell['heldout_xy_mm'], 2)} outcomes={outcomes} flags={','.join(cell['flags']) or 'none'}"
    )


def write_results(config: ExperimentConfig, run: RunLayout) -> list[Path]:
    """Results of every scene that has eval files. Returns the files written."""
    from sensor_sim.eval.dataset import dataset_summary
    from sensor_sim.eval.results_charts import write_result_charts
    from sensor_sim.eval.studies import study_markdown, study_tables

    run.report.mkdir(parents=True, exist_ok=True)
    written = []
    for scene in config.scenes:
        keys = found_cells(run, scene, config.seed)
        order = {name: index for index, name in enumerate(config.eval.conditions)}
        keys.sort(key=lambda key: (key[0], order.get(key[1], 99), key[2]))
        cells = [cell for key in keys if (cell := cell_result(run, scene, *key, config.seed)) is not None]
        suffix = "" if len(config.scenes) == 1 else f"_{scene}"
        dataset_path = run.report / f"dataset{suffix}.json"
        transitions = run.episodes(scene) / "transitions.json"
        dataset = _json(dataset_path)
        current = dataset_path.is_file() and dataset_path.stat().st_mtime >= _mtime(transitions)
        if not current and transitions.is_file() and (transitions.parent / "observations.npz").is_file():
            first = read_run_json(transitions)[:1]
            if first and "hand_xyz" in first[0]:
                dataset = dataset_summary(run.episodes(scene))
                dataset_path.write_text(json.dumps(finite(dataset), indent=2) + "\n", encoding="utf-8")
                written.append(dataset_path)
        if not cells:
            continue
        compared = comparisons(cells)
        studies = study_tables(run, scene, cells, config.seed)
        table = run.report / f"results{suffix}.json"
        table.write_text(
            json.dumps(finite({"scene": scene, "cells": cells, "comparisons": compared, "studies": studies}), indent=2)
            + "\n",
            encoding="utf-8",
        )
        text = run.report / f"results{suffix}.md"
        text.write_text(markdown(scene, cells, compared, dataset or None) + study_markdown(studies), encoding="utf-8")
        sheet = run.report / f"results{suffix}.csv"
        with sheet.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for cell in cells:
                outcomes = ";".join(f"{name}:{count}" for name, count in cell["outcomes"].items())
                writer.writerow({**cell, "outcomes": outcomes, "flags": ";".join(cell["flags"])})
        charts = write_result_charts(run, scene, cells, config.seed)
        written += [table, text, sheet, *charts]
        event_line("results_written", scene=scene, cells=len(cells), path=str(text), charts=len(charts))
    return written


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0
