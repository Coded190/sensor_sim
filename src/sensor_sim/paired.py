"""Rebuild the five-role ACT comparison from compact per-start records."""

import numpy as np

from sensor_sim.utils.files import write_json

ROLES = {
    ("s0_rgb", 0.0, False): "rgb",
    ("stokes", 0.0, False): "polarization",
    ("stokes", 0.3, False): "dropout",
    ("stokes", 0.0, True): "polarization_removed",
    ("stokes", 0.3, True): "dropout_polarization_removed",
}


def validated(rows, label):
    values = {}
    for row in rows:
        start = row.get("seed")
        coverage = row.get("coverage")
        if type(start) is not int or start in values or start not in range(10000, 10030):
            raise ValueError(f"{label}: invalid or duplicate seed {start}")
        if row.get("success") not in (0, 1) or not isinstance(coverage, (int, float)) or not 0 <= coverage <= 1:
            raise ValueError(f"{label}: invalid success or coverage at {start}")
        values[start] = (int(row["success"]), coverage)
    if len(values) != 30:
        raise ValueError(f"{label}: missing starts")
    return values


def summarize(results, destination):
    if set(results) != {0, 1, 2}:
        raise ValueError("Expected training seeds 0, 1, 2")
    lines = [
        "# Polarizing camouflage | ACT",
        "",
        "Paired differences in percentage points with within-seed 95% percentile intervals. 10,000 draws per seed. Recovery and regression counts refer to success.",
        "",
    ]
    summaries = []
    for seed, records in sorted(results.items()):
        if set(records) != set(ROLES.values()):
            raise ValueError(f"seed {seed}: mismatched roles {set(records) ^ set(ROLES.values())}")
        series = {
            key: validated(record["episodes"], f"{record.get('path', '')} {seed}/{key}")
            for key, record in records.items()
        }
        starts = sorted(series["rgb"])
        lines += [f"## Training seed {seed}", "", "| Role | Success | Coverage |", "|---|---|---|"]
        for role, rows in series.items():
            lines.append(
                f"| {role} | {sum(v[0] for v in rows.values())}/30 | {100 * np.mean([v[1] for v in rows.values()]):.2f}% |"
            )
        lines += ["", "| Comparison | Success pp | Coverage pp | Recovered | Regressed |", "|---|---|---|---|---|"]
        values = {key: np.array([rows[start] for start in starts]) for key, rows in series.items()}
        boot = np.random.default_rng(seed).integers(len(starts), size=(10_000, len(starts)))
        comparisons = {}
        for key, left, right in (
            ("polarization_gain", "rgb", "polarization"),
            ("polarization_gain_with_dropout", "rgb", "dropout"),
            ("dropout_gain_intact", "polarization", "dropout"),
            ("dropout_gain_without_polarization", "polarization_removed", "dropout_polarization_removed"),
        ):
            delta = 100 * (values[right] - values[left])
            intervals = np.quantile(delta[boot].mean(axis=1), (0.025, 0.975), axis=0)
            comparisons[key] = {
                metric: {"delta_pp": float(delta[:, i].mean()), "interval_95_pp": intervals[:, i].tolist()}
                for i, metric in enumerate(("success", "coverage"))
            }
            changes = delta[:, 0]
            up, down = int((changes > 0).sum()), int((changes < 0).sum())
            comparisons[key].update(recoveries=up, regressions=down)
            cells = [
                f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"
                for mean, (low, high) in zip(delta.mean(axis=0), intervals.T, strict=True)
            ]
            lines.append(f"| {key} | {cells[0]} | {cells[1]} | {up} | {down} |")
        lines.append("")
        summaries.append(
            {
                "bootstrap_rng_seed": seed,
                "training_seed": seed,
                "episode_starts": starts,
                "successes": {key: int(rows[:, 0].sum()) for key, rows in values.items()},
                "coverage_mean": {key: float(rows[:, 1].mean()) for key, rows in values.items()},
                "comparisons": comparisons,
            }
        )
    write_json(
        destination,
        {
            "schema": 1,
            "draws": 10000,
            "interval": "within-seed paired percentile 95%",
            "seeds": summaries,
            "positive_success_gain_in_every_seed": {
                key: all(row["comparisons"][key]["success"]["delta_pp"] > 0 for row in summaries)
                for key in summaries[0]["comparisons"]
            },
        },
        indent=2,
    )
    destination.with_suffix(".md").write_text("\n".join(lines))
