"""Timeline / free-sensor helpers used by the Gantt remeasure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sensor_sim.envs.timing import free_sensor_s
from sensor_sim.utils.timeline import TimelineRecorder, lane_for_sensor_job


def test_free_sensor_subtracts_measured_call_not_budget():
    assert free_sensor_s("act", 0.05) == pytest.approx(0.35)


def test_lane_mapping():
    assert lane_for_sensor_job("stereo_left") == "stereo_physical"
    assert lane_for_sensor_job("approximate_stereo_right") == "stereo_approximate"
    assert lane_for_sensor_job("approximate_rgb") == "other_sensors_approximate"
    assert lane_for_sensor_job("polarization") == "other_sensors_physical"


def test_timeline_orders_and_writes(tmp_path: Path):
    recorder = TimelineRecorder()
    with recorder.span("policy", "call"):
        pass
    recorder.add("stereo_approximate", "approximate_stereo_left", recorder.t0, recorder.t0 + 0.01)
    path = recorder.write(tmp_path / "timeline.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["intervals"]) == 2
    assert payload["intervals"][0]["lane"] == "policy"
    assert payload["intervals"][1]["duration_s"] == pytest.approx(0.01)
