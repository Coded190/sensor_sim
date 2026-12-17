import json

import pytest
from scripts.experiments.rq1_analysis import DIRECTIONS, SEEDS, VIEWS, restore_splits
from scripts.experiments.rq1_delay_report import CONDITIONS, RECIPES, STARTS, report


def test_restore_splits():
    record = {
        "provenance": {side: {"scene": {"sampler": {"splits": {"dev": [12, 15]}}}} for side in ("source", "target")}
    }
    restore_splits(record)
    for side in record["provenance"].values():
        assert side["scene"]["sampler"]["splits"]["dev"] == (12, 15)
    broken = json.loads(json.dumps(record))
    broken["provenance"]["target"]["scene"]["sampler"]["splits"]["dev"] = [12, "15"]
    with pytest.raises(ValueError):
        restore_splits(broken)


def test_delay_report(tmp_path):
    weights = {}
    for view in VIEWS:
        cell = "raised-plastic-" + view
        for train in SEEDS:
            rows = []
            for recipe in RECIPES:
                weights[cell, train, recipe] = recipe
                for condition, (_, pattern) in CONDITIONS.items():
                    if recipe == "rgb" and pattern != "none":
                        continue
                    for seed in STARTS:
                        rows.append(
                            json.dumps(
                                dict(
                                    cell=cell,
                                    train_seed=train,
                                    recipe=recipe,
                                    condition=condition,
                                    seed=seed,
                                    direction=DIRECTIONS[seed % 4],
                                    weights=recipe,
                                    success=int(train == 2),
                                    coverage=0.4,
                                )
                            )
                        )
            (tmp_path / f"{view}-seed{train}.jsonl").write_text("\n".join(rows))
    results = report(tmp_path, weights)
    assert len(results) == 15
    assert results["dropout/absent"]["overall"]["success"] == pytest.approx(1 / 3)
    assert results["rgb/delay2"]["by_seed"][2]["successes"] == 32
    path = tmp_path / "right-seed2.jsonl"
    lines = path.read_text().splitlines()
    for bad in [
        lines[:-1],
        lines + [lines[0]],
        [lines[0].replace('"weights": "rgb"', '"weights": "wrong"'), *lines[1:]],
    ]:
        path.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            report(tmp_path, weights)
