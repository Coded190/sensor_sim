"""SmolVLA reads one camera per image sensor and the IMU in its state."""

from __future__ import annotations

import importlib.util
import types

import numpy as np
import pytest
import torch

from sensor_sim.paths import repo_path
from sensor_sim.policies.factory import make_policy
from sensor_sim.policies.smolvla.cameras import CONDITIONS, camera_image, camera_names
from sensor_sim.sensors.measurements import SENSOR_CONDITIONS


def test_the_lerobot_copy_of_the_conditions_matches_the_sensor_conditions():
    assert CONDITIONS == {name: (tuple(sensors), bool(imu)) for name, (sensors, imu) in SENSOR_CONDITIONS.items()}


def _measurements(rng: np.random.Generator) -> dict:
    return {
        "policy": {
            "images": {
                "rgb": rng.random((3, 128, 128), dtype=np.float32) * 1.4,
                "polarization": np.concatenate([rng.random((1, 128, 128)), rng.uniform(-1, 1, (2, 128, 128))]).astype(
                    np.float32
                ),
                "stereo": rng.random((3, 128, 128), dtype=np.float32),
                "itof": np.concatenate([rng.uniform(-1, 1, (2, 128, 128)), rng.random((1, 128, 128))]).astype(
                    np.float32
                ),
                "events": np.log1p(rng.poisson(0.5, (2, 128, 128))).astype(np.float32),
            },
            "stereo_right": rng.random((3, 128, 128), dtype=np.float32),
            "imu": rng.standard_normal(6).astype(np.float32),
        }
    }


@pytest.mark.parametrize("condition", list(SENSOR_CONDITIONS))
def test_observation_batch_has_one_camera_per_sensor_in_the_unit_range(condition):
    policy = make_policy("smolvla", condition=condition)
    measurements = _measurements(np.random.default_rng(0))
    packet = {"state": np.arange(8, dtype=np.float32)}
    batch = policy.observation_batch(packet, measurements)
    sensors, use_imu = SENSOR_CONDITIONS[condition]
    cameras = [key.removeprefix("observation.images.") for key in batch if key.startswith("observation.images.")]
    assert tuple(cameras) == camera_names(sensors)
    for key, value in batch.items():
        if key.startswith("observation.images."):
            assert value.shape == (1, 3, 128, 128)
            assert float(value.min()) >= 0.0 and float(value.max()) <= 1.0
    assert batch["observation.state"].shape == (1, 14 if use_imu else 8)
    arrays = policy._arrays(batch)
    assert sorted(arrays) == sorted([*(f"cam_{name}" for name in cameras), "state", "task"])


def test_camera_maps_invert_the_shared_layouts():
    measurements = _measurements(np.random.default_rng(1))
    images = measurements["policy"]["images"]
    itof = camera_image("itof", images)
    np.testing.assert_allclose(itof[0] * 2 - 1, images["itof"][0], atol=1e-6)
    polarization = camera_image("polarization", images)
    np.testing.assert_allclose(polarization[0], images["polarization"][0], atol=1e-6)
    events = camera_image("events", images)
    counts = np.expm1(images["events"])
    np.testing.assert_allclose(events[1], counts[1] / (1 + counts[1]), atol=1e-6)
    stacked = camera_image("itof", {"itof": np.stack([images["itof"]] * 2)})
    assert stacked.shape == (2, 3, 128, 128)


def test_the_worker_feeds_each_feature_its_own_camera(tmp_path):
    spec = importlib.util.spec_from_file_location("smolvla_worker", repo_path("scripts", "policy", "smolvla_worker.py"))
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    features = {"observation.images.wrist": None, "observation.images.itof": None, "observation.images.extra": None}
    config = types.SimpleNamespace(image_features=features, robot_state_feature=types.SimpleNamespace(shape=(14,)))
    worker._POLICY = types.SimpleNamespace(config=config)
    wrist = np.full((3, 4, 4), 0.25, dtype=np.float32)
    itof = np.full((3, 4, 4), 0.75, dtype=np.float32)
    path = tmp_path / "obs.npz"
    np.savez(path, cam_wrist=wrist, cam_itof=itof, state=np.ones(14, dtype=np.float32), task=np.asarray(["push"]))
    batch = worker._batch(str(path))
    assert torch.equal(batch["observation.images.itof"], torch.from_numpy(itof))
    assert torch.equal(batch["observation.images.extra"], torch.from_numpy(wrist))
    assert batch["observation.state"].shape == (14,) and batch["task"] == "push"


def test_each_replan_sends_its_own_repeatable_noise_seed():
    from sensor_sim.policies.factory import make_policy

    policy = make_policy("smolvla", condition="s0_rgb")
    sent = []

    class _Worker:
        def request(self, payload, arrays):
            sent.append(payload["noise_seed"])
            return {"action_chunk": np.zeros((8, 5)).tolist()}

        def close(self):
            pass

    policy.worker = _Worker()
    batch = {"observation.images.wrist": torch.zeros(1, 3, 4, 4), "observation.state": torch.zeros(1, 8)}
    for seed in (3, 4, 3):
        policy.reset(seed)
        for _ in range(2):
            policy.predict_action_chunk(batch)
    assert len(set(sent[:4])) == 4 and sent[:2] == sent[4:]


def test_stored_image_features_equal_the_live_encoder_and_leave_the_policy_unchanged():
    path = repo_path("scripts", "policy", "train_smolvla.py")
    spec = importlib.util.spec_from_file_location("train_smolvla", path)
    assert spec is not None and spec.loader is not None
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    class Encoder:
        def embed_image(self, image):
            return image.flatten(2).mean(-1, keepdim=True) * 3.0

    class Policy:
        """The two methods of LeRobot's policy that turn images into features."""

        def __init__(self):
            names = [trainer.CAMERAS.IMAGE_PREFIX + name for name in ("wrist", "itof")]
            self.config = types.SimpleNamespace(image_features=names)
            self.model = types.SimpleNamespace(vlm_with_expert=Encoder())

        def prepare_images(self, batch):
            images = [batch[name] * 2.0 - 1.0 for name in self.config.image_features if name in batch]
            return images, [torch.ones(len(image), dtype=torch.bool) for image in images]

        def features(self, batch):
            images, masks = self.prepare_images(batch)
            return [self.model.vlm_with_expert.embed_image(image) for image in images], masks

    policy = Policy()
    frames = np.random.default_rng(0).random((2, 10, 3, 8, 8), dtype=np.float32)
    cameras = {"wrist": frames[0], "itof": frames[1]}
    draw = np.array([7, 2, 2])
    batch = {trainer.CAMERAS.IMAGE_PREFIX + name: torch.from_numpy(value[draw]) for name, value in cameras.items()}
    live, live_masks = policy.features(batch)
    stored = trainer.ImageFeatures(policy, cameras, "cpu", batch=4)
    with stored.batch(draw):
        cached, masks = policy.features({})  # the images are not needed any more
    assert all(torch.allclose(a, b) for a, b in zip(live, cached, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(live_masks, masks, strict=True))
    again, _ = policy.features(batch)
    assert all(torch.equal(a, b) for a, b in zip(live, again, strict=True))
