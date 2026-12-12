"""Room lighting: panel placement, radiance calibration and the scene-dict edits."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sensor_sim.paths import scene_root
from sensor_sim.scenes import lighting
from sensor_sim.scenes.support import RoomRaycaster


def _square(z: float, half: float = 3.0) -> dict:
    return {
        "id": f"plane_{z}",
        "vertices": [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]],
        "faces": [[0, 1, 2, 3]],
    }


PLACEMENT = {"base_position_m": [0.0, -0.4, 0.9], "t_position_m": [0.0, 0.1, 0.9], "goal_position_m": [0.0, 0.3, 0.9]}


def test_panel_hangs_below_the_ceiling_over_the_setup():
    geometry = lighting.panel_geometry(PLACEMENT, RoomRaycaster([_square(0.9), _square(2.2)]))
    assert geometry["ceiling_z_m"] == pytest.approx(2.2)
    assert geometry["center_m"][2] == pytest.approx(2.2 - lighting.PANEL_CLEARANCE_M)
    assert geometry["center_m"][:2] == pytest.approx([0.0, 0.0])


def test_panel_height_is_capped_without_a_ceiling():
    geometry = lighting.panel_geometry(PLACEMENT, RoomRaycaster([_square(0.9)]))
    assert geometry["ceiling_z_m"] is None
    assert geometry["center_m"][2] == pytest.approx(0.9 + lighting.PANEL_MAX_HEIGHT_M)


def test_solve_radiance_meets_the_target_and_ambient_share():
    rng = np.random.default_rng(0)
    env = rng.uniform(0.02, 0.08, (64, 64))
    panel = rng.uniform(0.05, 0.15, (64, 64))
    a, b = lighting.solve_radiance(env, panel)
    total = a * env + b * panel
    assert total.mean() == pytest.approx(lighting.TARGET_MEAN)
    assert (a * env).mean() == pytest.approx(lighting.AMBIENT_SHARE * lighting.TARGET_MEAN)
    assert np.percentile(total, 99) <= lighting.P99_MAX + 1e-9


def test_solve_radiance_caps_the_99th_percentile():
    env = np.full((32, 32), 1.0)
    panel = np.zeros((32, 32))
    panel[:4] = 10.0  # a hot spot on 12.5 % of pixels
    a, b = lighting.solve_radiance(env, panel)
    assert np.percentile(a * env + b * panel, 99) == pytest.approx(lighting.P99_MAX)


@pytest.mark.parametrize("scene", ["kitchen1", "diningroom", "ultramodern"])
def test_every_room_has_a_calibrated_lighting_file(scene):
    record = json.loads((scene_root(scene) / lighting.LIGHTING_FILE).read_text(encoding="utf-8"))
    assert record["environment_radiance"] > 0.0
    (panel,) = record["panels"]
    assert panel["radiance"] > 0.0
    if record["ceiling_z_m"] is not None:
        assert panel["center_m"][2] < record["ceiling_z_m"]
    wrist = record["calibration"]["views"]["wrist"]["after"]
    assert wrist["p99"] <= lighting.P99_MAX + 1e-3


def test_apply_lighting_replaces_the_old_panel_and_scales_the_environment():
    pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba.variant import require_variant

    try:
        require_variant()
    except Exception as exc:  # no CUDA variant on this machine
        pytest.skip(str(exc))
    scene = {"ceiling_panel": {}, "environment": {"type": "constant", "radiance": {"type": "rgb", "value": [1, 1, 1]}}}
    lighting.apply_lighting(
        scene, {"environment_radiance": 0.5, "panels": [{"center_m": [0, 0, 2], "size_m": [1, 1], "radiance": 3.0}]}
    )
    assert "ceiling_panel" not in scene
    assert scene["environment"]["radiance"]["value"] == [0.5, 0.5, 0.5]
    assert scene["light_panel_0"]["emitter"]["radiance"]["value"] == [3.0, 3.0, 3.0]
