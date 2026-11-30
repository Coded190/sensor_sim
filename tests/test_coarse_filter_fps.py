"""Clock parsing for the persistent VisionSIM frame-rate run."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.qualification.time_coarse_filter_fps import cycles_clock_seconds, frame_durations, steady_state


def test_reset_clock_is_the_frame_time():
    log = "\n".join(
        [
            "Fra:1 | Time:00:01.20 | Finished",
            "Fra:2 | Time:00:00.40 | Finished",
            "Fra:3 | Time:00:00.40 | Finished",
        ]
    )
    durations, mode = frame_durations(cycles_clock_seconds(log))
    assert mode == "reset"
    assert durations == [1.2, 0.4, 0.4]


def test_accumulated_clock_uses_consecutive_differences():
    log = "\n".join(
        [
            "Fra:1 | Time:00:00.10 | Sample 0",
            "Fra:1 | Time:00:02.00 | Finished",
            "Fra:2 | Time:00:02.10 | Sample 0",
            "Fra:2 | Time:00:02.50 | Finished",
            "Fra:3 | Time:00:02.60 | Sample 0",
            "Fra:3 | Time:00:03.00 | Finished",
        ]
    )
    durations, mode = frame_durations(cycles_clock_seconds(log))
    assert mode == "accumulated"
    assert durations == [2.0, 0.5, 0.5]


def test_steady_state_is_median_of_frames_after_the_first():
    summary = steady_state([3.0, 0.2, 0.4, 0.3, 0.5, 0.1, 0.6, 0.25])
    assert summary["frame_1_seconds"] == 3.0
    assert summary["median_frames_2_to_8_seconds"] == 0.3
    assert summary["steady_state_frames_per_second"] == 1.0 / 0.3
