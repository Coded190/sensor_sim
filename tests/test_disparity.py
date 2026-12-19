"""Sensor method audit A6: SGM disparity against the true disparity of a known scene."""

import numpy as np
import pytest

from sensor_sim.sensors.disparity import disparity_error, focal_px, sgm_disparity, true_disparity

pytest.importorskip("cv2")


def _textured_pair(shift_px: float, width: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """A random texture seen by two eyes: the left image is the right one shifted right by ``shift_px``."""
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter, shift

    texture = gaussian_filter(rng.random((width, width + 64)), 1.0)
    right = texture[:, 32 : 32 + width]
    left = shift(texture, (0.0, shift_px), order=3, mode="nearest")[:, 32 : 32 + width]
    return np.repeat(left[..., None], 3, axis=-1), np.repeat(right[..., None], 3, axis=-1)


@pytest.mark.parametrize("shift_px", [6.0, 11.5])
def test_sgm_recovers_a_known_fronto_parallel_plane(shift_px):
    left, right = _textured_pair(shift_px)
    estimate = sgm_disparity(left, right)
    truth = np.full(estimate.shape, shift_px)
    error = disparity_error(estimate, truth, estimate.shape[1])
    assert error["disparity_epe_px"] < 0.5
    assert error["disparity_matched"] > 0.8


def test_true_disparity_is_f_b_over_perpendicular_depth():
    wrist = {"origin_m": [0, 0, 0], "target_m": [0, 0, -1], "up": [0, 1, 0], "fov_deg": 90.0}
    width = 64
    f = focal_px(wrist, width)
    assert f == pytest.approx(32.0)
    # A plane 1 m ahead: every ray's distance is 1 / cos, so the disparity is the same everywhere.
    from sensor_sim.sensors.polarization import camera_rays

    rays = camera_rays(wrist, width, width)[0]
    distance = 1.0 / -rays[..., 2]
    assert true_disparity(distance, wrist) == pytest.approx(np.full((width, width), f * 0.018), rel=1e-9)


def test_tiny_films_are_skipped_not_failed():
    tiny = np.ones((8, 8, 3))
    assert np.isnan(sgm_disparity(tiny, tiny)).all()
    assert disparity_error(np.full((8, 8), np.nan), np.ones((8, 8)), 8)["disparity_epe_px"] is None
