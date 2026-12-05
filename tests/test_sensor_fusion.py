"""Sensor-set parsing and one fused ACT step."""

import numpy as np
import torch

from sensor_sim.policy.sensor_fusion import encode_sensor, parse_scenes, parse_sensor_sets, train_fused


def test_scenes_and_sensor_sets_reject_unknown_names():
    assert parse_scenes("kitchen1,ultramodern") == ("kitchen1", "ultramodern")
    try:
        parse_scenes("livingroom")
    except ValueError as exc:
        assert "unknown_scene" in str(exc)
    else:
        raise AssertionError("livingroom should be rejected")
    runs = parse_sensor_sets("s0_rgb,stereo+imu,stokes")
    assert runs[0]["images"] == () and runs[0]["use_imu"] is False
    assert runs[1]["images"] == ("stereo",) and runs[1]["use_imu"] is True
    assert runs[2]["images"] == ("polarization",)
    try:
        parse_sensor_sets("lidar")
    except ValueError as exc:
        assert "unknown_sensor" in str(exc)
    else:
        raise AssertionError("lidar should be rejected")


def test_each_sensor_image_is_three_channels_in_unit_interval():
    rgb = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float64).reshape(32, 32, 3)
    previous = np.clip(rgb * 0.5, 0.0, 1.0)
    for name in ("polarization", "stereo", "itof", "events"):
        image = encode_sensor(name, rgb, previous, eye_b=1.0 - rgb)
        assert image.shape == (32, 32, 3)
        assert image.min() >= -1e-6
        assert image.max() <= 1.0 + 1e-6


def test_fused_train_runs_two_steps_and_scores_twenty_forwards():
    device = torch.device("cpu")
    rgb = torch.zeros(2, 3, 32, 32)
    state = torch.zeros(2, 8)
    extras = {"stereo": torch.zeros(2, 3, 32, 32)}
    imu = torch.zeros(2, 6)
    target = torch.zeros(2, 8, 5)
    target[:, :, 4] = 1.0
    result = train_fused(
        scene="kitchen1",
        run={"name": "stereo+imu", "images": ("stereo",), "use_imu": True},
        seed=0,
        steps=2,
        device=device,
        rgb=rgb,
        state=state,
        extras=extras,
        imu=imu,
        target=target,
        eval_episodes=4,
    )
    assert result["steps"] == 2
    assert len(result["loss_steps"]) == 2
    assert result["loss_steps"][-1] == result["loss"]
    assert 0.0 <= result["closeness_percent"] <= 100.0
    assert result["eval_episodes"] == 4
    assert 0.0 <= result["success_rate"] <= 1.0
    assert result["condition"] == "stereo+imu"
