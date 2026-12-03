"""DoLP, the AoLP gate, and the shared S1/S2/S3 scale."""

import numpy as np

from sensor_sim.policy.polarization_image import display_color, display_gray, polarization_panels, review_rgb, wrist_rgb
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES


def _image() -> np.ndarray:
    image = np.zeros((2, 2, 15), dtype=np.float32)
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    for band in "RGB":
        image[:, :, index[f"S0.{band}"]] = 1.0
        image[:, :, index[f"S1.{band}"]] = 0.6
        image[:, :, index[f"S2.{band}"]] = 0.8
        image[:, :, index[f"S3.{band}"]] = -0.1
    image[0, 0, index["S0.R"]] = 1.0
    image[1, 1, index["S1.R"]] = 0.0
    image[1, 1, index["S1.G"]] = 0.0
    image[1, 1, index["S1.B"]] = 0.0
    image[1, 1, index["S2.R"]] = 0.0
    image[1, 1, index["S2.G"]] = 0.0
    image[1, 1, index["S2.B"]] = 0.0
    return image


def test_dolp_aolp_gate_and_shared_scale():
    panels = polarization_panels(_image())
    assert panels["wrist"].shape == (2, 2, 3)
    assert panels["wrist_dolp"].shape == (2, 2)
    assert panels["wrist_s3"].shape == (2, 2)
    assert not np.shares_memory(panels["wrist_s1"], panels["wrist_s3"])
    np.testing.assert_allclose(panels["wrist_dolp"][0, 0], 1.0, atol=1e-5)
    assert panels["wrist_aolp"][1, 1] == 0.0
    assert panels["aolp_gated_count"] >= 1
    assert panels["s_scale"] >= 1e-4
    gray = display_gray("wrist_s1", panels["wrist_s1"], s_scale=panels["s_scale"])
    assert gray.shape == (2, 2)
    assert float(gray.min()) >= 0.0
    assert float(gray.max()) <= 1.0


def test_display_color_separates_sign_and_angle():
    panels = polarization_panels(_image())
    scale = float(panels["s_scale"])
    positive = display_color("wrist_s1", np.array([[scale]], dtype=np.float32), s_scale=scale)[0, 0]
    negative = display_color("wrist_s1", np.array([[-scale]], dtype=np.float32), s_scale=scale)[0, 0]
    assert positive[0] > positive[2]
    assert negative[2] > negative[0]
    dolp0 = display_color("wrist_dolp", np.array([[0.0]], dtype=np.float32), s_scale=scale)[0, 0]
    dolp1 = display_color("wrist_dolp", np.array([[1.0]], dtype=np.float32), s_scale=scale)[0, 0]
    assert float(dolp1[0]) > float(dolp0[0])
    keep = np.array([[False]], dtype=bool)
    gated = display_color("wrist_aolp", np.array([[0.4]], dtype=np.float32), s_scale=scale, aolp_keep=keep)[0, 0]
    assert float(gated.sum()) == 0.0


def test_review_scale_maps_the_s0_percentile_to_one():
    image = np.zeros((4, 4, 15), dtype=np.float32)
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    for band in "RGB":
        image[:, :, index[f"S0.{band}"]] = 0.05
    shown, scale, p99 = review_rgb(image)
    assert abs(p99 - 0.05) < 1e-6
    assert abs(scale - 20.0) < 1e-4
    assert shown.shape == (4, 4, 3)
    np.testing.assert_allclose(shown, 1.0, atol=1e-5)
    fixed = wrist_rgb(image)
    assert float(fixed.max()) < 1.0
