"""The approximate stack was called fast until 2026-12-18; old configs, command lines and run files still load."""

from __future__ import annotations

import json

from sensor_sim.config import load_config
from sensor_sim.stacks import APPROXIMATE, legacy_path, read_run_json, stack_name, upgrade_legacy


def test_old_stack_name_maps_to_approximate():
    assert stack_name("fast") == APPROXIMATE == "approximate"
    assert stack_name("physical") == "physical"


def test_a_config_written_with_fast_loads_as_approximate(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text("collect:\n  versions: [fast, physical]\npolicy:\n  version: fast\neval:\n  version: fast\n")
    config = load_config(path)
    assert config.collect.versions == ("approximate", "physical")
    assert config.policy.version == "approximate"
    assert config.eval.version == "approximate"
    assert load_config(None, ["policy.version=fast"]).policy.version == "approximate"


def test_old_run_keys_and_identifiers_are_renamed_but_paths_and_words_are_not(tmp_path):
    old = {
        "fast_seconds": 0.1,
        "latency_fast": {"fast": 1},
        "gaps": {"disparity_mae": 0.2},
        "version": "fast",
        "frames": "/runs/eval/kitchen1/fast/all",
        "note": "a faster render",
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old))
    new = read_run_json(path)
    assert new["approximate_seconds"] == 0.1 and new["latency_approximate"] == {"approximate": 1}
    assert new["gaps"] == {"pair_difference_mae": 0.2}
    assert new["version"] == "approximate"
    assert new["frames"] == old["frames"] and new["note"] == old["note"]
    assert upgrade_legacy(new) == new  # current files pass through unchanged


def test_eval_files_of_old_runs_are_found_under_fast(tmp_path):
    old = tmp_path / "eval" / "kitchen1" / "fast" / "all" / "act" / "seed0.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    assert legacy_path(tmp_path / "eval" / "kitchen1" / "approximate" / "all" / "act" / "seed0.json") == old
    new = tmp_path / "eval" / "kitchen1" / "approximate" / "all" / "act" / "seed1.json"
    assert legacy_path(new) == new  # nothing old to fall back to: the new path
