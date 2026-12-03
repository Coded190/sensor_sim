"""Shared ceiling-panel numbers."""

import math

from sensor_sim.policy.scene_artifacts import PANEL_AREA_M2, PANEL_POWER_W, PANEL_RADIANCE, panel_record


def test_panel_power_is_lambertian():
    record = panel_record()
    assert record["center_m"] == [14.369, 5.952, 2.2]
    assert abs(PANEL_POWER_W - math.pi * PANEL_RADIANCE * PANEL_AREA_M2) < 1e-9
    assert abs(record["power_w"] - 402.12385965949354) < 1e-6
