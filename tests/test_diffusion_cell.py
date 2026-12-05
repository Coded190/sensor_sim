"""One diffusion step, a full-chunk denoise, and the ACT-state refusal."""

import math

import torch

from sensor_sim.policy.nets import PolicyNet, load_rgb_weights
from sensor_sim.policy.sensor_fusion import train_fused


def test_diffusion_smoke_step_denoise_and_refusal():
    device = torch.device("cpu")
    rgb = torch.zeros(2, 3, 32, 32)
    state = torch.zeros(2, 8)
    target = torch.zeros(2, 8, 5)
    target[:, :, 0] = 0.005
    target[:, :, 4] = 1.0
    result = train_fused(
        scene="kitchen1",
        run={"name": "s0_rgb", "images": (), "use_imu": False},
        seed=0,
        steps=1,
        device=device,
        rgb=rgb,
        state=state,
        extras=None,
        imu=None,
        target=target,
        eval_episodes=1,
        kind="diffusion",
        dropout=0.0,
    )
    assert result["loss_kind"] == "epsilon_mse"
    assert result["policy"] == "diffusion"
    assert result["noise_net"] == "mlp_flat"
    assert math.isfinite(result["loss"])
    assert math.isfinite(result["position_error_m"])
    assert result["position_error_m"] < 5.0
    model = PolicyNet("diffusion", use_second=False, dropout=0.0)
    chunk = model.sample_chunk(rgb, state)
    assert tuple(chunk.shape) == (2, 8, 5)
    try:
        load_rgb_weights(PolicyNet("diffusion", use_second=False), PolicyNet("act", use_second=False).state_dict())
    except ValueError as exc:
        assert "policy_mismatch" in str(exc) or "act_state_refused" in str(exc)
    else:
        raise AssertionError("an ACT state dict must be refused")
