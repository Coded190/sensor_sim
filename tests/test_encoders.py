"""Shared sensor inputs, stems, datasets and the ACT and Diffusion policies built on them."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sensor_sim.config import load_config
from sensor_sim.policies.base import ACTION, OBS_IMAGE, OBS_IMU, OBS_STATE
from sensor_sim.policies.encoders.data import FRAMES, POLICY_CHANNELS, episode_samples, frame_keys, gather
from sensor_sim.policies.factory import load_policy, make_policy
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.measurements import SENSOR_CONDITIONS, condition_spec
from sensor_sim.sensors.policy_inputs import (
    LAYOUT_VERSION,
    events_input,
    itof_input_from_phase,
    itof_input_from_taps,
    polarization_input,
)
from sensor_sim.training.log import dataset_identity

TINY = {
    "act": {
        "dim_model": 32,
        "n_heads": 4,
        "dim_feedforward": 64,
        "n_encoder_layers": 1,
        "n_vae_encoder_layers": 1,
        "dropout": 0.0,
    },
    "diffusion": {
        "down_dims": [32, 64],
        "diffusion_step_embed_dim": 16,
        "spatial_softmax_num_keypoints": 4,
        "imu_features": 8,
    },
}
CONDITIONS = [name for name in SENSOR_CONDITIONS if name != "polarization"]  # "polarization" is an alias of "stokes"


def test_itof_iq_from_taps_matches_the_ideal_phase():
    phase = np.linspace(0.0, 0.9, 12).reshape(3, 4)
    angles = 2 * np.pi * np.arange(4) / 4
    amplitude = np.linspace(0.2, 1.0, 12).reshape(3, 4)
    taps = np.stack([0.5 + amplitude * np.cos(angle - 2 * np.pi * phase) for angle in angles])
    physical = itof_input_from_taps(taps)
    approximate = itof_input_from_phase(phase, amplitude)
    assert physical.shape == approximate.shape == (3, 3, 4)
    np.testing.assert_allclose(physical[:2], approximate[:2], atol=1e-6)
    np.testing.assert_allclose(physical[2], 0.5 + np.log10(amplitude / 0.25) / 8, atol=1e-6)
    # Since layout 6 the approximate stack carries the same amplitude channel (was a constant 1).
    np.testing.assert_allclose(approximate[2], physical[2], atol=1e-6)


def test_itof_amplitude_is_not_scaled_by_the_brightest_pixel():
    # The hand 12 mm from the lens must not change what the counter and the T read.
    distance, albedo = np.array([[0.23, 0.10, 0.23]]), np.array([[0.1, 0.1, 0.5]])
    angles = 2 * np.pi * np.arange(4) / 4
    phase = 2 * np.pi * distance / 7.4948

    def read(d, rho, angle):
        return itof_input_from_taps(np.stack([0.25 * rho / d**2 * np.cos(a - angle) for a in angles]))

    scene = read(distance, albedo, phase)[2]
    with_hand = read(np.append(distance, 0.0124).reshape(1, 4), np.append(albedo, 0.5).reshape(1, 4), np.zeros((1, 4)))
    np.testing.assert_allclose(with_hand[2, 0, :3], scene[0], atol=1e-6)
    assert 0.9 < with_hand[2, 0, 3] < 1.0  # bright, and not clipped
    assert np.ptp(scene) > 0.08  # distance and albedo are both visible


def test_polarization_input_is_dolp_and_normalized_linear_stokes():
    s0 = np.array([[1.0, 2.0, 0.0]])
    s1 = np.array([[0.3, 0.0, 0.0]])
    s2 = np.array([[0.4, -1.0, 0.0]])
    image = polarization_input(np.stack([s0, s1, s2]))
    np.testing.assert_allclose(image[:, 0, 0], [0.5, 0.3, 0.4], atol=1e-6)
    np.testing.assert_allclose(image[:, 0, 1], [0.5, 0.0, -0.5], atol=1e-6)
    np.testing.assert_array_equal(image[:, 0, 2], 0.0)  # unlit pixel


def test_event_input_is_two_log_count_channels():
    image = events_input(np.array([[0.0, 3.0]]), np.array([[1.0, 0.0]]))
    np.testing.assert_allclose(image, np.log1p([[[0.0, 3.0]], [[1.0, 0.0]]]).astype(np.float32))


def _rows(count: int, offset: float = 0.0) -> list[dict]:
    return [
        {"state": [offset + index] * 8, "action": [offset + index] * 5, "label": [offset + index] * 5}
        for index in range(count)
    ]


def test_episode_samples_pad_at_both_ends_like_lerobot():
    samples = episode_samples(_rows(20), horizon=16, n_obs_steps=2, drop_last=7)
    assert len(samples) == 20 - 7
    assert samples[0]["frames"] == [0, 0]
    assert samples[0]["action"][:, 0].tolist() == [0, *range(15)]
    assert not samples[0]["action_is_pad"].any()
    assert samples[1]["frames"] == [0, 1]
    last = samples[-1]
    assert last["frames"] == [11, 12]
    assert last["action"][:, 0].tolist() == [*range(11, 20), *([19] * 7)]
    assert last["action_is_pad"].tolist() == [False] * 9 + [True] * 7
    act = episode_samples(_rows(20), horizon=8)
    assert len(act) == 20 and act[0]["frames"] == [0] and act[0]["action"][:, 0].tolist() == list(range(8))
    assert act[-1]["action_is_pad"].sum() == 7


def _observations(frames: int, rng: np.random.Generator, version: str = "physical") -> dict[str, np.ndarray]:
    arrays = {}
    for name, channels in POLICY_CHANNELS.items():
        arrays[f"{version}_{name}"] = rng.random((frames, channels, 128, 128), dtype=np.float32)
    arrays[f"{version}_stereo_right"] = rng.random((frames, 3, 128, 128), dtype=np.float32)
    arrays[f"{version}_imu"] = rng.standard_normal((frames, 6)).astype(np.float32)
    return arrays


def test_gather_indexes_frames_once_per_sample_step():
    from sensor_sim.policies.encoders.data import frame_dataset

    rng = np.random.default_rng(0)
    observations = _observations(20, rng)
    samples = episode_samples(_rows(20), horizon=16, n_obs_steps=2, drop_last=7)
    keys = frame_keys(("stereo",), True)
    data = frame_dataset(observations, samples, version="physical", keys=keys)
    assert data[FRAMES + f"{OBS_IMAGE}.rgb"].shape == (20, 3, 128, 128)
    batch = gather(data, torch.tensor([0, 3]))
    assert batch[f"{OBS_IMAGE}.stereo_right"].shape == (2, 2, 3, 128, 128)
    assert batch[OBS_IMU].shape == (2, 2, 6) and batch[ACTION].shape == (2, 16, 5)
    expected = torch.from_numpy(observations["physical_rgb"][[2, 3]].astype(np.float16)).float()
    torch.testing.assert_close(batch[f"{OBS_IMAGE}.rgb"][1], expected)


def _batch(policy, size: int = 2, steps: int = 1) -> dict:
    sensors, use_imu = condition_spec(policy.config.condition)
    batch = {OBS_STATE: torch.rand(size, steps, 8), ACTION: torch.rand(size, policy.training_horizon(), 5)}
    for key in frame_keys(sensors, use_imu):
        if key == OBS_IMU:
            batch[key] = torch.randn(size, steps, 6)
        else:
            name = key.removeprefix(f"{OBS_IMAGE}.")
            channels = POLICY_CHANNELS["stereo" if name == "stereo_right" else name]
            batch[key] = torch.rand(size, steps, channels, 128, 128)
    return batch


@pytest.mark.parametrize("kind", ["act", "diffusion"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_every_condition_trains_and_predicts(kind, condition, tmp_path):
    torch.manual_seed(0)
    policy = make_policy(kind, condition=condition, **TINY[kind])
    batch = _batch(policy, steps=policy.n_obs_steps)
    loss, info = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    if kind == "act":
        names = [*policy.model.image_names, *(["imu"] if policy.model.use_imu else [])]
        assert set(info) == {"l1", "kld", *(f"masked_{name}" for name in names)}
        assert all(info[f"masked_{name}"] == 0 for name in names)
    trunks = [name for name in policy.model.state_dict() if ".trunks." in name]
    expected = {"rgb", *condition_spec(condition)[0]}
    assert {name.split(".trunks.")[1].split(".")[0] for name in trunks} == expected
    policy.eval()
    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape == (2, 8, 5)
    loaded = load_policy(policy.save_pretrained(tmp_path / "ckpt"))
    torch.testing.assert_close(loaded.predict_action_chunk(batch), chunk)


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_modality_dropout_one_removes_every_sensor_but_rgb(kind):
    torch.manual_seed(0)
    policy = make_policy(kind, condition="stereo_imu", modality_dropout=1.0, **TINY[kind])
    policy.train()
    batch = _batch(policy, steps=policy.n_obs_steps)
    other = dict(batch)
    other[f"{OBS_IMAGE}.stereo"] = torch.rand_like(batch[f"{OBS_IMAGE}.stereo"])
    other[OBS_IMU] = torch.randn_like(batch[OBS_IMU])
    torch.manual_seed(1)
    first, _ = policy(batch)
    torch.manual_seed(1)
    second, _ = policy(other)
    torch.testing.assert_close(first, second)
    plain = make_policy(kind, condition="stereo_imu", **TINY[kind])
    plain.load_state_dict(policy.state_dict())
    plain.train()
    torch.manual_seed(1)
    third, _ = plain(other)
    assert not torch.allclose(first, third)


def test_diffusion_draws_fresh_noise_per_replan_and_repeats_after_a_reload(tmp_path):
    policy = make_policy("diffusion", condition="s0_rgb", **TINY["diffusion"])
    batch = _batch(policy, steps=policy.n_obs_steps)
    path = policy.save_pretrained(tmp_path / "final")
    first, again = load_policy(path).eval(), load_policy(path).eval()
    chunks = [first.predict_action_chunk(batch) for _ in range(2)]
    assert not torch.equal(chunks[0], chunks[1])
    for chunk in chunks:
        torch.testing.assert_close(again.predict_action_chunk(batch), chunk)
    # An episode's noise depends on its seed, not on the episodes that ran before it.
    first.reset(7)
    again.reset(8)
    other = again.predict_action_chunk(batch)
    again.reset(7)
    torch.testing.assert_close(again.predict_action_chunk(batch), first.predict_action_chunk(batch))
    first.reset(8)
    torch.testing.assert_close(first.predict_action_chunk(batch), other)


def test_diffusion_executes_the_actions_from_the_current_step():
    from sensor_sim.policies.diffusion.modeling_diffusion import ddim_timesteps, squaredcos_alphas_cumprod

    assert ddim_timesteps(100, 8) == [84, 72, 60, 48, 36, 24, 12, 0]
    alphas = squaredcos_alphas_cumprod(100)
    assert 0.99 < float(alphas[0]) <= 1.0 and float(alphas[-1]) < 1e-3
    policy = make_policy("diffusion", condition="s0_rgb", **TINY["diffusion"])
    assert policy.training_horizon() == 16 and policy.n_obs_steps == 2


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_each_policy_overfits_a_tiny_dataset(kind):
    torch.manual_seed(0)
    policy = make_policy(kind, condition="s0_rgb", **TINY[kind])
    batch = _batch(policy, size=4, steps=policy.n_obs_steps)
    batch[ACTION] = torch.linspace(-1, 1, batch[ACTION].numel()).view_as(batch[ACTION])
    data = {FRAMES + key: value[:, -1] for key, value in batch.items() if key.startswith(OBS_IMAGE)}
    data[OBS_STATE] = batch[OBS_STATE]
    data[ACTION] = batch[ACTION]
    policy.normalizer.fit(ACTION, batch[ACTION], channel_dim=-1)
    policy.normalizer.fit(OBS_STATE, batch[OBS_STATE], channel_dim=-1)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    start = policy.n_obs_steps - 1

    def chunk_error() -> float:
        # Diffusion draws fresh noise per chunk, and one draw's error varies by about 0.1.
        policy.eval()
        errors = [policy.predict_action_chunk(batch) - batch[ACTION][:, start : start + 8] for _ in range(20)]
        policy.train()
        return float(torch.stack(errors).abs().mean())

    before = chunk_error()
    losses = []
    for _ in range(300 if kind == "diffusion" else 150):
        loss, info = policy(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(info["l1"] if kind == "act" else info["mse"])
    # Epsilon MSE is drawn at random noise levels, so it stays noisy; the samples are checked too.
    bound = 0.1 if kind == "act" else 0.5
    assert np.mean(losses[-10:]) < bound * np.mean(losses[:3])
    assert chunk_error() < 0.75 * before


def test_ddim_with_the_exact_epsilon_returns_the_clean_sample():
    from sensor_sim.policies.diffusion.modeling_diffusion import ddim_step, ddim_timesteps, squaredcos_alphas_cumprod

    alphas = squaredcos_alphas_cumprod(100)
    clean = torch.linspace(-0.9, 0.9, 32).view(1, 16, 2)
    sample = torch.randn(1, 16, 2, generator=torch.Generator().manual_seed(0))
    steps = ddim_timesteps(100, 8)
    one = torch.ones(())
    for step in steps:
        alpha = alphas[step]
        epsilon = (sample - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        previous = step - 12
        sample = ddim_step(sample, epsilon, alpha, alphas[previous] if previous >= 0 else one, 1.0)
    torch.testing.assert_close(sample, clean, atol=1e-4, rtol=0)


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_the_trainer_fits_a_collected_run(kind, tmp_path):
    from sensor_sim.training.trainer import train

    rng = np.random.default_rng(0)
    rows = []
    for episode in range(2):
        for step, row in enumerate(_rows(18, offset=episode)):
            rows.append(dict(row, episode=episode, step=step, view_matched=1))
    layout = RunLayout(tmp_path)
    folder = layout.episodes("kitchen1")
    folder.mkdir(parents=True)
    (folder / "transitions.json").write_text(json.dumps(rows))
    np.savez(folder / "observations.npz", **_observations(len(rows), rng))
    (folder / "collect_summary.json").write_text(json.dumps({"input_layout": LAYOUT_VERSION}))
    options = [f"policy.options.{key}={json.dumps(value)}" for key, value in TINY[kind].items()]
    config = load_config(
        None,
        [
            "sim.type=fake",
            f"policy.type={kind}",
            "policy.condition=stereo_imu",
            "train.steps=3",
            "train.batch_size=2",
            *options,
        ],
    )
    checkpoint = train(config, layout, "kitchen1")
    metrics = json.loads((checkpoint / "metrics.json").read_text())
    assert metrics["n_obs_steps"] == (2 if kind == "diffusion" else 1)
    assert metrics["chunks"] == 2 * (18 - (7 if kind == "diffusion" else 0))
    assert metrics["dataset"] == dataset_identity(folder) and metrics["input_layout"] == LAYOUT_VERSION
    policy = load_policy(checkpoint)
    assert policy.stats()[f"{OBS_IMAGE}.rgb:mean"] != [0.0, 0.0, 0.0]
    # Demos stored with another tensor layout are refused.
    (folder / "collect_summary.json").write_text("{}")
    with pytest.raises(ValueError, match="input_layout"):
        train(config, layout, "kitchen1")


def test_act_warms_up_decays_and_clips_so_the_image_stem_survives():
    from sensor_sim.policies.factory import make_policy

    policy = make_policy("act", condition="s0_rgb")
    factors = [policy.lr_factor(step, 12500) for step in (0, 499, 6250, 12500)]
    assert factors[0] == pytest.approx(1 / 500) and factors[1] > 0.99
    assert factors[2] == pytest.approx(0.5) and factors[3] == pytest.approx(0.0)
    assert policy.config.grad_clip_norm == 1.0
    assert make_policy("act", condition="s0_rgb", lr_warmup_steps=0).lr_factor(0, 10) == 1.0


def _torchvision_weights() -> dict[str, torch.Tensor]:
    """Random weights with the names and shapes of torchvision's ResNet-18."""

    def norm(name, channels):
        return {
            f"{name}.{key}": torch.rand(channels) + 0.5 for key in ("weight", "bias", "running_mean", "running_var")
        }

    weights = {"conv1.weight": torch.randn(64, 3, 7, 7), "fc.weight": torch.randn(1000, 512), **norm("bn1", 64)}
    before = 64
    for layer, channels in enumerate((64, 128, 256, 512), start=1):
        for block in range(2):
            name = f"layer{layer}.{block}"
            weights[f"{name}.conv1.weight"] = torch.randn(channels, before, 3, 3)
            weights[f"{name}.conv2.weight"] = torch.randn(channels, channels, 3, 3)
            weights |= norm(f"{name}.bn1", channels) | norm(f"{name}.bn2", channels)
            if before != channels:
                weights[f"{name}.downsample.0.weight"] = torch.randn(channels, before, 1, 1)
                weights |= norm(f"{name}.downsample.1", channels)
            before = channels
    return weights


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_pretrained_stems_start_from_the_given_weights_and_learn_slowly(kind, monkeypatch, tmp_path):
    from sensor_sim.policies.encoders import pretrained

    weights = _torchvision_weights()
    monkeypatch.setattr(pretrained, "imagenet_weights", lambda: weights)
    policy = make_policy(kind, condition="all", pretrained_stems=True, **TINY[kind])
    assert pretrained.load_imagenet(policy) == 5  # rgb, polarization, stereo, iToF, events
    trunks = policy.model.stems.trunks if kind == "act" else policy.model.encoder.stems.trunks
    torch.testing.assert_close(trunks["itof"].stem[0].weight, weights["conv1.weight"])
    torch.testing.assert_close(trunks["stereo"].trunk.layers[7].conv2.weight, weights["layer4.1.conv2.weight"])
    # A gray image gives events (2 channels) and RGB (3) the same response.
    gray = torch.rand(1, 1, 32, 32)
    responses = [trunks[name].stem[0](gray.repeat(1, count, 1, 1)) for name, count in (("events", 2), ("rgb", 3))]
    torch.testing.assert_close(*responses, rtol=1e-3, atol=1e-3)

    rest, slow = policy.make_optimizer(1e-4).param_groups
    assert rest["lr"] == 1e-4 and slow["lr"] == pytest.approx(1e-5)
    assert len(rest["params"]) + len(slow["params"]) == len(list(policy.parameters()))
    assert not any("norm" in name or "stem.1" in name for name, _ in trunks["rgb"].named_parameters())  # frozen

    def no_download():
        raise AssertionError("a checkpoint holds its own weights")

    monkeypatch.setattr(pretrained, "imagenet_weights", no_download)
    policy.save_pretrained(tmp_path)
    loaded = load_policy(tmp_path)
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)


def test_stems_are_from_scratch_unless_asked():
    policy = make_policy("act", condition="s0_rgb", **TINY["act"])
    assert isinstance(policy.model.stems.trunks["rgb"].stem[1], torch.nn.GroupNorm)
    assert len(policy.make_optimizer(1e-4).param_groups) == 1


def test_act_logs_masks_applied_to_encoder_and_decoder(monkeypatch):
    from sensor_sim.policies.act import modeling_act

    policy = make_policy("act", condition="stokes", pretrained_stems=True, **TINY["act"])
    batch = _batch(policy)
    recorded = []

    def masks(batch, names, rate, device, **kwargs):
        return {"rgb": torch.ones(batch, device=device), "polarization": torch.arange(batch, device=device).float()}

    monkeypatch.setattr(modeling_act, "modality_keep", masks)

    def capture(module, args, kwargs):
        recorded.append(kwargs["key_padding_mask"])

    policy.model.encoder[0].self_attn.register_forward_pre_hook(capture, with_kwargs=True)
    policy.model.decoder[0].multihead_attn.register_forward_pre_hook(capture, with_kwargs=True)
    loss, info = policy(batch)
    assert info["masked_rgb"] == 0 and info["masked_polarization"] == 0.5
    assert len(recorded) == 2
    for padding in recorded:
        count = (padding.shape[1] - 2) // 2
        assert count > 0 and not padding[1].any()
        assert not padding[0, : 2 + count].any() and padding[0, 2 + count :].all()
    loss.backward()
    rgb, pol = (policy.model.stems.trunks[key].stem[0].weight for key in ("rgb", "polarization"))
    assert rgb.data_ptr() != pol.data_ptr()
    for weight in (rgb, pol):
        assert weight.grad is not None and torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0


def test_pose_probe_split_and_training_only_fit():
    from sensor_sim.training.probe import ridge_pose_probe

    def split(seed):
        return np.arange(6).reshape(3, 2), np.eye(3, 4), np.full(3, seed), np.zeros(3, bool)

    for ids in ((1, 1, 2), (1, 2, 1), (1, 2, 2)):
        with pytest.raises(ValueError, match="disjoint"):
            ridge_pose_probe(*map(split, ids))
    train, valid, test = map(split, (1, 2, 3))
    result = ridge_pose_probe(train, valid, test)
    other = split(4)
    other[0][:] = 10000
    expanded = tuple(np.concatenate(pair) for pair in zip(test, other, strict=True))
    changed = ridge_pose_probe(train, valid, expanded)
    assert changed["alpha"] == result["alpha"]
    assert changed["episodes"][0] == result["episodes"][0]
