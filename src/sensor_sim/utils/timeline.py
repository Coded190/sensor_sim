"""Wall-interval recorder for closed-loop Gantt charts.

Intervals use ``time.perf_counter()`` seconds relative to ``t0``. One baseline
episode is enough to compare sensor lanes; speed-up A/B needs a second capture."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Interval:
    lane: str
    name: str
    t0: float
    t1: float
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return float(self.t1) - float(self.t0)


class TimelineRecorder:
    """Thread-safe list of labeled intervals for one process."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.intervals: list[Interval] = []

    def span(self, lane: str, name: str, **meta) -> _Span:
        return _Span(self, lane, name, meta)

    def add(self, lane: str, name: str, t0: float, t1: float, **meta) -> None:
        with self._lock:
            self.intervals.append(
                Interval(lane=lane, name=name, t0=float(t0) - self.t0, t1=float(t1) - self.t0, meta=dict(meta))
            )

    def to_json(self) -> dict:
        rows = [asdict(item) for item in self.intervals]
        for row in rows:
            row["duration_s"] = float(row["t1"]) - float(row["t0"])
        return {"t0_perf_counter": self.t0, "intervals": rows}

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")
        return path


class _Span:
    def __init__(self, recorder: TimelineRecorder, lane: str, name: str, meta: dict) -> None:
        self.recorder = recorder
        self.lane = lane
        self.name = name
        self.meta = meta
        self._start = 0.0

    def __enter__(self) -> _Span:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.recorder.add(self.lane, self.name, self._start, time.perf_counter(), **self.meta)


_ACTIVE: TimelineRecorder | None = None


def set_timeline(recorder: TimelineRecorder | None) -> None:
    global _ACTIVE
    _ACTIVE = recorder


def timeline() -> TimelineRecorder | None:
    return _ACTIVE


def lane_for_sensor_job(name: str) -> str:
    """Map grab_jobs names onto Gantt lanes."""
    if name in {"stereo_left", "stereo_right"}:
        return "stereo_physical"
    if name in {"approximate_stereo_left", "approximate_stereo_right"}:
        return "stereo_approximate"
    if name.startswith("approximate_"):
        return "other_sensors_approximate"
    return "other_sensors_physical"
