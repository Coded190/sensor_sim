"""Classify helper and stereo log parser smoke checks."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.policy.bench_stereo_speedups import classify_variants, parse_log
from scripts.policy.classify_sensor_budget import classify
from sensor_sim.policy.closed_loop import chunk_budget_s, free_sensor_s


def test_free_sensor_definition():
    assert free_sensor_s("act", 0.05) == chunk_budget_s("act") - 0.05
    assert free_sensor_s("diffusion", 0.175) == chunk_budget_s("diffusion") - 0.175


def test_classify_fits_against_free_window():
    budgets = {
        "act": {"free_sensor_s": 0.3, "chunk_budget_s": 0.4, "policy_call_s_median": 0.1},
        "diffusion": {"free_sensor_s": 0.05, "chunk_budget_s": 0.2, "policy_call_s_median": 0.15},
        "smolvla": {"free_sensor_s": 1.5, "chunk_budget_s": 50 / 30, "policy_call_s_median": 0.16},
    }
    sensors = {"fast_stereo_left": 0.2, "fast_stereo_right": 0.2}
    rows = classify(budgets, sensors)
    assert rows["act"]["fits"]["fast_stereo_left"] is True
    assert rows["diffusion"]["fits"]["fast_stereo_left"] is False
    assert rows["smolvla"]["fits"]["fast_stereo_left"] is True


def test_parse_stereo_log(tmp_path: Path):
    log = tmp_path / "eval.log"
    log.write_text(
        "\n".join(
            [
                "event=sensor_render camera=rgb spp=1 seconds=7.1 name=fast_stereo_left",
                "event=sensor_render camera=rgb spp=1 seconds=7.2 name=fast_stereo_right",
                "event=stereo_parallel seconds=7.3 left=fast_stereo_left right=fast_stereo_right",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_log(log)
    assert parsed["medians"]["fast_stereo_left"] == 7.1
    assert parsed["medians"]["stereo_pair_wall_s"] == 7.3
    budgets = {"act": {"free_sensor_s": 0.35}, "diffusion": {"free_sensor_s": 0.05}, "smolvla": {"free_sensor_s": 1.5}}
    report = classify_variants(budgets, {"parallel": parsed})
    assert report["parallel"]["by_policy"]["act"]["fits"] is False
    assert report["parallel"]["by_policy"]["smolvla"]["fits"] is False
