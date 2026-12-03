"""One start line and one end line per step, plus the same row in ``steps.jsonl``.

``run_id`` is created by the entry point and copied into every line. A child
step does not mint another id. ``duration_ms`` is the caller's ``perf_counter``
interval around the work. Writing the line is outside that interval.
"""

from __future__ import annotations

import json
from pathlib import Path

STATUSES = ("started", "succeeded", "failed", "timed_out")
REASONS = (
    "ok",
    "room_rgb_shape",
    "room_rgb_timeout",
    "snapshot_missing_field",
    "mitsuba_load_failed",
    "mitsuba_oom",
    "mitsuba_reload_failed",
    "stokes_channel_count",
    "stokes_nonfinite",
    "panel_shape",
    "panel_scale_zero",
    "sync_incomplete",
    "video_encode_failed",
    "gpu_mem",
    "control_window",
    "duration_ceiling",
    "policy_device",
    "policy_failed",
    "link_missing",
    "sheet_failed",
)
_FIELD_ORDER = (
    "run_id",
    "frame_index",
    "step",
    "status",
    "duration_ms",
    "reason",
    "path",
    "gpu_used_mib",
    "missing",
    "usd_reread",
    "ply_rewritten",
    "scene_reloaded",
    "capture_gap_s",
    "release_skew_s",
    "spp",
)


class StepLogError(ValueError):
    """A log line is missing a required field or uses an unknown code."""


class StepLog:
    """Stdout ``event=`` lines and a JSONL file with the same fields."""

    def __init__(self, run_dir: Path, run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = str(run_id)
        self.path = self.run_dir / "steps.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []

    def start(self, step: str, *, frame_index: int | None = None, **fields) -> None:
        self._write(step, "started", frame_index=frame_index, **fields)

    def end(
        self,
        step: str,
        *,
        status: str,
        reason: str,
        duration_ms: float,
        frame_index: int | None = None,
        **fields,
    ) -> None:
        if status == "started":
            raise StepLogError("reason=end_status")
        if reason not in REASONS:
            raise StepLogError(f"reason=unknown_reason code={reason}")
        self._write(step, status, frame_index=frame_index, reason=reason, duration_ms=round(float(duration_ms), 3), **fields)

    def _write(self, step: str, status: str, *, frame_index: int | None, **fields) -> None:
        if status not in STATUSES:
            raise StepLogError(f"reason=unknown_status status={status}")
        row = {"event": step, "run_id": self.run_id, "step": step, "status": status}
        if frame_index is not None:
            row["frame_index"] = int(frame_index)
        for key, value in fields.items():
            if value is not None:
                row[key] = value
        if status != "started" and ("duration_ms" not in row or "reason" not in row):
            raise StepLogError("reason=end_fields")
        text = _format(row)
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.rows.append(row)


def unfinished(rows: list[dict]) -> list[tuple[str, int | None]]:
    """Steps that printed ``started`` and have no later end line.

    The pair is ``(step, frame_index)``. ``frame_index`` is ``None`` for a
    run-level step. A process that died inside a step leaves that pair here.
    """
    open_steps: dict[tuple[str, int | None], None] = {}
    for row in rows:
        key = (str(row["step"]), row.get("frame_index"))
        if row["status"] == "started":
            open_steps[key] = None
        elif row["status"] in {"succeeded", "failed", "timed_out"}:
            open_steps.pop(key, None)
    return list(open_steps)


def _format(row: dict) -> str:
    parts = [f"event={row['event']}"]
    used = {"event"}
    for key in _FIELD_ORDER:
        if key in row:
            parts.append(f"{key}={_token(row[key])}")
            used.add(key)
    for key in sorted(row):
        if key not in used:
            parts.append(f"{key}={_token(row[key])}")
    return " ".join(parts)


def _token(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(_token(item) for item in value)
    text = str(value).replace(" ", "_")
    return text
