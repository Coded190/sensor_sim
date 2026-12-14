"""The vendored v2e emulator keeps its noise and its clock when nothing in the picture moves."""

import numpy as np
import pytest


def test_noise_stays_steady_after_many_frames_without_signal():
    from sensor_sim.sensors.emulated import _visionsim

    _visionsim()
    emulator = pytest.importorskip("visionsim.emulate.dvs.v2e.emulator").EventEmulator(seed=0)
    frame = np.full((32, 32), 1.0)  # dim: no pixel reaches the contrast threshold
    produced = [emulator.generate_events(frame, 0.05 * step) for step in range(151)]
    counts = [0 if events is None else len(events) / frame.size for events in produced[1:]]
    # 5 Hz of shot noise over 50 ms steps: 0.25 events per pixel
    assert min(counts) > 0.15
    assert max(counts) < 0.35
