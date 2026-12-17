from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.experiments.rq1_controls import (
    POLARIZATION,
    REPLAN,
    STEPS,
    report,
    settings,
    shuffle_rollout,
    shuffle_training,
)

from sensor_sim.policies.base import ACTION, OBS_STATE
from sensor_sim.policies.encoders.data import ACTION_IS_PAD, FRAME_INDEX, FRAMES, gather
from sensor_sim.policies.factory import make_policy

EPISODES = 6
RGB = "observation.images.rgb"


def dataset():
    """Every frame holds its own index, so a batch shows which frame it got."""
    count = EPISODES * STEPS
    frames = torch.arange(count).view(-1, 1, 1, 1).expand(-1, 3, 2, 2).float()
    return {
        FRAMES + RGB: frames,
        FRAMES + POLARIZATION: frames,
        FRAME_INDEX: torch.arange(count).view(-1, 1),
        OBS_STATE: torch.zeros(count, 8),
        ACTION: torch.zeros(count, 8, 5),
        ACTION_IS_PAD: torch.zeros(count, 8, dtype=torch.bool),
    }


def test_training_shuffle_keeps_the_step_and_loses_the_episode():
    policy = shuffle_training(SimpleNamespace(gather=gather), 0)
    draw = torch.full((6000,), 2 * STEPS + 40)
    batch = policy.gather(dataset(), draw)
    assert (batch[RGB][:, 0, 0, 0, 0] == 290).all()
    shown = batch[POLARIZATION][:, 0, 0, 0, 0].long()
    assert (shown % STEPS == 40).all()
    share = torch.bincount(shown // STEPS, minlength=EPISODES) / len(draw)
    assert share.min() > 0.14 and share.max() < 0.19  # uniform is 1/6


def test_training_shuffle_is_redrawn_and_repeatable():
    draw = torch.arange(64)
    a = shuffle_training(SimpleNamespace(gather=gather), 1)
    b = shuffle_training(SimpleNamespace(gather=gather), 1)
    first, second = (a.gather(dataset(), draw)[POLARIZATION] for _ in range(2))
    assert not torch.equal(first, second)
    assert torch.equal(first, b.gather(dataset(), draw)[POLARIZATION])


def test_rollout_shuffle_replaces_only_polarization():
    seen = []
    policy = SimpleNamespace(
        reset=lambda seed=None: None,
        observation_batch=lambda packet, m, allow_dark: seen.append(m["policy"]),
    )
    frames = np.arange(EPISODES * STEPS, dtype=np.float32)[:, None, None, None] * np.ones((1, 3, 2, 2), np.float32)
    shuffle_rollout(policy, frames)
    live = {"policy": {"images": {"rgb": np.full((3, 2, 2), -1.0), "polarization": np.full((3, 2, 2), -2.0)}}}

    def episode(seed):
        seen.clear()
        policy.reset(seed)
        for _ in range(0, STEPS, REPLAN):
            policy.observation_batch({}, live)
        assert all((p["images"]["rgb"] == -1).all() for p in seen)
        return [int(p["images"]["polarization"][0, 0, 0]) for p in seen]

    shown = episode(30000)
    assert [f % STEPS for f in shown] == list(range(0, STEPS, REPLAN))
    assert len({f // STEPS for f in shown}) > 1
    assert episode(30000) == shown and episode(30001) != shown
    assert (live["policy"]["images"]["polarization"] == -2).all()


@pytest.mark.parametrize("training", [True, False])
def test_masked_rgb_cannot_reach_the_action(training):
    torch.manual_seed(0)
    policy = make_policy("act", condition="s0_rgb", dim_model=32, n_heads=2, dim_feedforward=32, dropout=0.0)
    policy.set_missing(("rgb",))
    policy.train(training)
    batch = {OBS_STATE: torch.randn(2, 8), RGB: torch.rand(2, 3, 128, 128)}
    other = {**batch, RGB: torch.rand(2, 3, 128, 128)}
    # Batch statistics may move in training, but the masked tokens must not change the output.
    assert torch.equal(policy.predict_action_chunk(batch), policy.predict_action_chunk(other))
    moved = {**batch, OBS_STATE: torch.randn(2, 8)}
    assert not torch.equal(policy.predict_action_chunk(batch), policy.predict_action_chunk(moved))


def test_settings_match_production():
    config = settings("state_only", "left", 2)
    assert config.eval.drop_sensors == ("rgb",) and config.train_seed == 2
    assert config.recipe().steps == 12500 and config.eval.episodes == 128


def test_report_signs():
    starts = list(range(30000, 30128))
    rng = np.random.default_rng(0)

    def role(rate):
        return dict(success=(rng.random((3, 2, 128)) < rate).astype(float), coverage=np.zeros((3, 2, 128)))

    main = dict(rgb=role(0.4), intact=role(0.8))
    controls = dict(state_only=role(0.05), shuffled=role(0.4), swapped=role(0.2))
    result = report(main, controls, starts)["comparisons"]
    assert result["polarization_content"]["gain"] and result["reliance_at_test"]["gain"]
    assert not result["extra_input_alone"]["gain"]
    assert result["rgb_over_state"]["mean"] > 0.2
