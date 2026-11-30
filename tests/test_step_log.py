"""Step log lines and the unfinished-step check."""

from sensor_sim.policy.step_log import StepLog, unfinished


def test_failed_step_records_reason(tmp_path):
    log = StepLog(tmp_path, "run-a")
    log.start("mitsuba_wrist", frame_index=2)
    log.end("mitsuba_wrist", status="failed", reason="mitsuba_oom", duration_ms=12.5, frame_index=2)
    text = (tmp_path / "steps.jsonl").read_text(encoding="utf-8")
    assert "status=failed" not in text
    assert '"reason": "mitsuba_oom"' in text
    assert '"status": "failed"' in text
    assert log.rows[-1]["run_id"] == "run-a"


def test_started_without_end_is_visible(tmp_path):
    log = StepLog(tmp_path, "run-b")
    log.start("isaac_room_rgb", frame_index=4)
    log.start("mitsuba_wrist", frame_index=4)
    log.end("mitsuba_wrist", status="succeeded", reason="ok", duration_ms=1.0, frame_index=4)
    open_steps = unfinished(log.rows)
    assert open_steps == [("isaac_room_rgb", 4)]
