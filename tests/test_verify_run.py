"""Checks of scripts/experiments/verify_run.py that need no GPU."""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "verify_run", Path(__file__).parents[1] / "scripts" / "experiments" / "verify_run.py"
)
assert SPEC is not None and SPEC.loader is not None
verify_run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_run)


def trace() -> dict[str, np.ndarray]:
    """One episode of four steps in which the T already lies on the goal."""
    return {
        "length": np.array([4]),
        "image_count": np.array([1]),
        "state": np.zeros((1, 4, 8)),
        "pinch_m": np.zeros((1, 4, 3)),
        "t_m": np.zeros((1, 4, 3)),
        "t_yaw_rad": np.zeros((1, 4)),
        "contact_n": np.zeros((1, 4)),
        "coverage": np.ones((1, 4)),
        "goal_m": np.zeros((1, 3)),
        "goal_yaw_rad": np.zeros(1),
        "seed": np.array([7]),
        "image": np.zeros((1, 1, 8, 8, 3), np.uint8),
        "image_step": np.zeros((1, 1), int),
    }


def test_trace_that_agrees_with_its_score_passes():
    assert verify_run.check_trace(trace(), [{"seed": 7, "coverage": 1.0, "success": True}]) == []


def test_trace_contradictions_are_found():
    wrong = trace()
    wrong["state"][0, 2, 1] = 1.0
    found = verify_run.check_trace(wrong, [{"seed": 8, "coverage": 0.5, "success": True}])
    assert len(found) == 4
    for text, part in zip(found, ("seeds", "coverage 1.00", "success", "joint jumps"), strict=True):
        assert part in text


def test_warnings_name_blank_and_invalid_inputs_only():
    good = {"invalid": 0, "blank": 50, "steps": 6250}  # the first event image of each demo is empty
    ranges = {"events": good, "polarization": {**good, "blank": 6250}, "rgb": {**good, "invalid": 3}}
    found = verify_run.sensor_warnings(ranges)
    assert found == ["polarization is constant in 6250 of 6250 steps", "rgb has 3 invalid values"]


def test_tiles_show_every_sensor_but_rgb_and_mark_removed_ones():
    rng = np.random.default_rng(0)
    channels = {"rgb": 3, "polarization": 3, "stereo": 3, "stereo_right": 3, "itof": 3, "events": 2}
    inputs = {
        step: {**{name: rng.random((count, 16, 16)) for name, count in channels.items()}, "imu": rng.random(6)}
        for step in (0, 8)
    }
    tiles = verify_run.input_tiles(inputs, "physical", 16, {"stereo", "imu"})
    assert sorted(tiles) == [0, 8]
    assert [title for title, _, gone in tiles[8] if gone] == [
        "Stereo left",
        "Stereo right",
        "IMU: acceleration",
        "IMU: turn rate",
    ]
    assert len(tiles[8]) == 10
    assert all(picture.dtype == np.uint8 and picture.shape[-1] == 3 for _, picture, _ in tiles[8])


def test_tiles_of_an_rgb_only_policy_are_empty():
    assert verify_run.input_tiles({0: {"rgb": np.ones((3, 8, 8))}}, "approximate", 8, set()) == {0: []}


def test_stereo_screen_recovers_known_shift_and_rejects_uniform_views(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts" / "experiments"))
    from kitchen1_screen import stereo_range

    left = np.random.default_rng(8).random((48, 64, 3))
    right = np.roll(left, -4, axis=1)
    ranges = stereo_range(left, right, 90, 0.018)
    expected = 0.018 * np.sqrt(32**2 + 0.5**2 + 0.5**2) / 4
    np.testing.assert_allclose(ranges[24, 32], expected)
    flat = np.ones_like(left)
    assert np.isnan(stereo_range(flat, flat, 90, 0.018)).all()
