"""Tables for the follow-up studies, built from eval files named ``seed<eval_key>.json``.

Every study row is paired with a reference on the same start poses:

- ``cross``: a policy run on the other sensor version, against the policy trained on that version.
- ``camouflage``: the same checkpoint in the nominal scene, and RGB alone in camouflage.
- ``drop``: the same checkpoint with every sensor present.
- ``samples``: the same cell trained on every demo.
- ``seeds``: the gain over RGB for each training seed. The spread between seeds is the noise
  that the intervals in the main tables leave out.
"""

from __future__ import annotations

import json

import numpy as np

from sensor_sim.eval.results import BASELINE, _change, cell_result, paired
from sensor_sim.runs import RunLayout

TITLES = {
    "cross": "Run on the other sensors, against the policy trained on those sensors",
    "camouflage": "T in the counter's colour, against the nominal scene (same checkpoint)",
    "camouflage_gain": "T in the counter's colour: change against RGB alone",
    "drop": "One sensor missing, against the same checkpoint with all sensors",
    "dropout": "Trained with modality dropout, against training without it (no sensor missing)",
    "samples": "Fewer demos, against all demos",
    "samples_gain": "Fewer demos: change against RGB alone with as many demos",
}


def _study_cells(run: RunLayout, scene: str, seed: int) -> list[dict]:
    """One cell per eval file that is not a main-grid cell, with its study settings."""
    cells = []
    for path in sorted((run.root / "eval" / scene).glob("*/*/*/seed*.json")):
        key = path.stem.removeprefix("seed")
        if key == str(seed):
            continue
        study = json.loads(path.read_text(encoding="utf-8")).get("study")
        if study is None:
            continue
        version, condition, policy = path.parts[-4:-1]
        checkpoint = key.split("-on_")[0].split("-without_")[0].split("-in_")[0]
        cell = cell_result(run, scene, policy, condition, version, key, checkpoint)
        if cell is not None:
            on = key.split("-on_")[1].split("-")[0] if "-on_" in key else version
            cells.append({**cell, **study, "key": key, "checkpoint": checkpoint, "sensor_version": on})
    return cells


def study_tables(run: RunLayout, scene: str, main: list[dict], seed: int) -> dict:
    """``cells``, one list of paired rows per table, and ``seeds``. Empty when no study was run."""
    cells = _study_cells(run, scene, seed)
    if not cells:
        return {}
    by_key = {(c["policy"], c["condition"], c["version"], str(seed)): c for c in main}
    by_key |= {(c["policy"], c["condition"], c["version"], c["key"]): c for c in cells}
    tables: dict[str, list[dict]] = {name: [] for name in TITLES}

    def add(table: str, cell: dict, reference: dict | None, note: str) -> None:
        if reference is None:
            return
        tables[table].append(
            {
                "policy": cell["policy"],
                "condition": cell["condition"],
                "version": cell["version"],
                "note": note,
                "coverage_mean": cell["coverage_mean"],
                "successes": cell["successes"],
                "episodes": cell["episodes"],
                "reference_coverage_mean": reference["coverage_mean"],
                **(paired(cell, reference) or {}),
            }
        )

    for cell in cells:
        policy, condition, version, key = (cell[name] for name in ("policy", "condition", "version", "key"))
        same = by_key.get((policy, condition, version, cell["checkpoint"]))
        rgb = by_key.get((policy, BASELINE, version, key)) if condition != BASELINE else None
        settings = sum((cell["sensor_version"] != version, bool(cell["dropped"]), bool(cell["challenge"])))
        if settings > 1:
            continue  # no table has a reference for combined settings
        if cell["sensor_version"] != version:
            other = cell["sensor_version"]
            add("cross", cell, by_key.get((policy, condition, other, cell["checkpoint"])), f"run on {other}")
        elif cell["dropped"]:
            trained = "with dropout" if cell["modality_dropout"] else "no dropout"
            add("drop", cell, same, f"without {', '.join(cell['dropped'])}; trained {trained}")
        elif cell["challenge"]:
            add("camouflage", cell, same, cell["challenge"])
            add("camouflage_gain", cell, rgb, cell["challenge"])
        elif cell["modality_dropout"]:
            add("dropout", cell, by_key.get((policy, condition, version, str(seed))), "all sensors present")
        elif cell["demos"]:
            add("samples", cell, by_key.get((policy, condition, version, str(seed))), f"{cell['demos']} demos")
            add("samples_gain", cell, rgb, f"{cell['demos']} demos")
    return {"cells": cells, "tables": tables, "seeds": _seed_rows(by_key)}


def _seed_rows(by_key: dict) -> list[dict]:
    """Mean coverage and gain over RGB of every cell that has several training seeds."""
    plain = {key: cell for key, cell in by_key.items() if key[3].isdigit()}
    rows = []
    for policy, condition, version in dict.fromkeys(key[:3] for key in plain):
        runs = {key[3]: cell for key, cell in plain.items() if key[:3] == (policy, condition, version)}
        if len(runs) < 2:
            continue
        coverage = [cell["coverage_mean"] for cell in runs.values()]
        gains = []
        if condition != BASELINE:
            for name, cell in runs.items():
                rgb = plain.get((policy, BASELINE, version, name))
                change = paired(cell, rgb) if rgb else None
                if change:
                    gains.append(change["coverage_change"])
        rows.append(
            {
                "policy": policy,
                "condition": condition,
                "version": version,
                "seeds": sorted(runs),
                "coverage_by_training_seed": coverage,
                "coverage_mean": float(np.mean(coverage)),
                "coverage_sd": float(np.std(coverage, ddof=1)),
                "gain_by_training_seed": gains,
                "successes": sum(cell["successes"] for cell in runs.values()),
                "episodes": sum(cell["episodes"] for cell in runs.values()),
            }
        )
    return rows


def study_markdown(studies: dict) -> str:
    if not studies:
        return ""
    lines = ["", "# Studies", "", "Changes are in mean coverage, in percentage points, with 95 % intervals over the",
             "start poses. Each one is paired with its reference on the same start poses."]  # fmt: skip
    for name, title in TITLES.items():
        rows = studies["tables"][name]
        if not rows:
            continue
        lines += ["", f"## {title}", "", "| Policy | Sensors | Trained on | Setting | Success | Coverage % | Reference % | Change (95 %) |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for row in rows:
            lines.append(
                f"| {row['policy']} | {row['condition']} | {row['version']} | {row['note']} "
                f"| {row['successes']}/{row['episodes']} | {100 * row['coverage_mean']:.0f} "
                f"| {100 * row['reference_coverage_mean']:.0f} | {_change(row)} |"
            )
    if studies["seeds"]:
        lines += [
            "",
            "## Training seeds",
            "",
            "SD is between training seeds. A gain is a finding only if it has the same sign for every seed.",
            "",
            "| Policy | Sensors | Version | Seeds | Success, all seeds | Coverage % (SD) | Gain over RGB, per seed |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in studies["seeds"]:
            gains = ", ".join(f"{100 * gain:+.0f}" for gain in row["gain_by_training_seed"]) or "–"
            lines.append(
                f"| {row['policy']} | {row['condition']} | {row['version']} | {len(row['seeds'])} "
                f"| {row['successes']}/{row['episodes']} | {100 * row['coverage_mean']:.0f} ({100 * row['coverage_sd']:.0f}) "
                f"| {gains} |"
            )
    return "\n".join(lines) + "\n"
