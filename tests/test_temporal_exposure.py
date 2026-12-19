"""RGB exposure: frames spread over the exposure that ends at each snapshot, averaged (sensor method audit C3)."""

import numpy as np
import pytest

from sensor_sim.sensors.measurements import _expose_rgb
from sensor_sim.sensors.temporal import exposure_fractions


def test_exposure_fractions_end_at_the_snapshot():
    # 10 ms over a 50 ms step, 4 frames: 0, 3.33, 6.67 ms before the snapshot (the snapshot itself is rendered).
    assert exposure_fractions(0.05, 0.010, 4) == pytest.approx([0.8, 1.0 - 0.2 * 2 / 3, 1.0 - 0.2 / 3])
    # An exposure longer than the step starts at the previous snapshot.
    assert exposure_fractions(0.05, 0.080, 3)[0] == pytest.approx(0.0)
    assert exposure_fractions(0.05, 0.0, 4) == [] and exposure_fractions(0.0, 0.010, 4) == []


class _Session:
    """An edge moving right at ``speed`` px/s; ``render`` places it by the packet's time."""

    def __init__(self, speed: float, exposure_s: float, count: int) -> None:
        self.speed, self.spp = speed, 16
        self.rgb_exposure_s, self.rgb_exposure_subframes = exposure_s, count
        self._previous_exposure_packet = None
        self.calls: list[tuple[float, int]] = []

    def image(self, time_s: float) -> np.ndarray:
        x = np.arange(400, dtype=np.float64)
        edge = 100.0 + self.speed * time_s
        return np.broadcast_to(np.clip(x - edge + 0.5, 0.0, 1.0)[None, :, None], (4, 400, 3)).copy()

    def render(self, packet, *, camera, spp, offset=None):
        self.calls.append((packet["time_s"], spp))
        return {"rgb": self.image(packet["time_s"])}


def _packet(time_s: float) -> dict:
    return {"time_s": time_s, "physics_step": int(round(time_s * 500)), "mitsuba_snapshot": {"wrist_camera": {}}}


def test_a_moving_edge_blurs_by_speed_times_exposure():
    speed, exposure, count = 2000.0, 0.010, 16  # px/s; a 20 px blur
    session = _Session(speed, exposure, count)
    first, second = _packet(0.0), _packet(0.05)
    products = {"rgb": session.image(0.0)}
    _expose_rgb(session, first, products, {})
    assert session.calls == []  # no earlier pose to blur over
    products = {"rgb": session.image(0.05)}
    seconds: dict[str, float] = {}
    _expose_rgb(session, second, products, seconds)
    assert len(session.calls) == count - 1 and all(spp == session.spp for _, spp in session.calls)
    row = products["rgb"][0, :, 0]
    ramp = np.nonzero((row > 0.0) & (row < 1.0))[0]
    width = ramp[-1] - ramp[0] + 1
    assert width == pytest.approx(speed * exposure, abs=2.0)
    # The edge's mean position sits half an exposure before the snapshot.
    centre = 100.0 + speed * (0.05 - exposure / 2)
    assert float(np.sum(1.0 - row)) == pytest.approx(centre, abs=0.5)
    assert seconds["rgb"] >= 0.0


def test_zero_exposure_leaves_the_frame_alone():
    session = _Session(2000.0, 0.0, 4)
    products = {"rgb": session.image(0.05)}
    before = products["rgb"].copy()
    _expose_rgb(session, _packet(0.05), products, {})
    np.testing.assert_array_equal(products["rgb"], before)
    assert session.calls == []
