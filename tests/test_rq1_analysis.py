import json
from itertools import product
from typing import Any

import numpy as np
import pytest
from scripts.experiments.rq1_analysis import DIRECTIONS, ROLES, SEEDS, VIEWS, analyse, load

STARTS = list(range(30000, 30128))
HASHES = {"scene_sha256": "a", "observations_sha256": "b"}


def study(root, rates) -> dict[str, Any]:
    """Thirty synthetic evaluations. Success has the given rate per role."""
    jobs = []
    rng = np.random.default_rng(0)
    for (role, (condition, dropout, dropped)), seed, view in product(ROLES.items(), SEEDS, VIEWS):
        cell = f"raised-plastic-{view}"
        output = f"{cell}/{role}-{seed}.json"
        jobs.append(
            dict(
                cell=cell,
                stage="eval",
                output=output,
                overrides=[
                    f"train.seed={seed}",
                    f"policy.condition={condition}",
                    f"policy.options.modality_dropout={dropout}",
                    f"eval.drop_sensors={json.dumps(dropped)}",
                ],
            )
        )
        won = rng.random(128) < rates[role]
        record = dict(
            plan="p",
            condition=condition,
            sensor_version="physical",
            policy="act",
            steps=125,
            eval_mode="sync",
            provenance=dict(source=HASHES, target=HASHES),
            study=dict(train_seed=seed, demos=52, modality_dropout=dropout, dropped=dropped, challenge=cell),
            episodes=[
                dict(
                    seed=s,
                    start=dict(direction=DIRECTIONS[s % 4]),
                    success=int(w),
                    coverage=0.95 if w else 0.2,
                    position_error_m=0.01 if w else 0.1,
                    yaw_error_deg=2.0 if w else 30.0,
                    outcome="success" if w else "miss",
                )
                for s, w in zip(STARTS, won, strict=True)
            ],
        )
        (root / cell).mkdir(exist_ok=True)
        (root / output).write_text(json.dumps(record))
    return dict(
        jobs=jobs,
        eval_ids=STARTS,
        cells={f"raised-plastic-{v}": HASHES for v in VIEWS},
        config=dict(collect=dict(episodes=52), eval=dict(steps=125)),
    )


RATES = dict(rgb=0.3, intact=0.8, dropout=0.8, missing=0.1, dropout_missing=0.4)


def test_known_effect(tmp_path):
    plan = study(tmp_path, RATES)
    result = analyse(*load(plan, tmp_path, "plastic"), STARTS)
    assert result["primary"]["gain"] and result["primary"]["mean"] == pytest.approx(0.5, abs=0.08)
    assert result["registered"]["removal"]["mean"] == pytest.approx(-0.7, abs=0.08)
    assert result["registered"]["promote_dropout"]
    errors = result["secondary"]["intact_minus_rgb_larger_is_better"]
    assert errors["position_error_m"]["mean"] > 0
    assert sum(result["secondary"]["outcomes"]["rgb"].values()) == 768


def test_no_effect(tmp_path):
    plan = study(tmp_path, dict.fromkeys(RATES, 0.5))
    assert not analyse(*load(plan, tmp_path, "plastic"), STARTS)["primary"]["gain"]


def test_no_partial_look(tmp_path):
    plan = study(tmp_path, RATES)
    (tmp_path / plan["jobs"][3]["output"]).unlink()
    with pytest.raises(ValueError, match="1 of 30"):
        load(plan, tmp_path, "plastic")


@pytest.mark.parametrize(
    "field, change",
    [
        ("dropped", lambda r: r["study"].update(dropped=["rgb"])),
        ("starts", lambda r: r["episodes"].reverse()),
        ("target_scene_sha256", lambda r: r["provenance"].update(target={**HASHES, "scene_sha256": "z"})),
        ("challenge", lambda r: r["study"].update(challenge="raised-matte-left")),
    ],
)
def test_wrong_record(tmp_path, field, change):
    plan = study(tmp_path, RATES)
    path = tmp_path / plan["jobs"][0]["output"]
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=field):
        load(plan, tmp_path, "plastic")
