"""The ACT policy network: zero-initialized sensor and IMU branches."""

from __future__ import annotations

import torch

from sensor_sim.policies.act.modeling_act import PolicyNet


def test_zero_init_sensor_and_imu_match_rgb_until_one_step():
    torch.manual_seed(0)
    model = PolicyNet("act", use_second=False, sensors=("stereo",))
    rgb = torch.randn(2, 3, 32, 32)
    state = torch.randn(2, 8)
    stereo = torch.randn(2, 3, 32, 32)
    imu = torch.randn(2, 6)
    model.eval()
    with torch.no_grad():
        baseline = model(rgb, state)
        with_sensors = model(rgb, state, extras={"stereo": stereo}, imu=imu)
    assert torch.allclose(baseline, with_sensors, atol=1e-5)
    model.train()
    loss = model(rgb, state, extras={"stereo": stereo}, imu=imu).sum()
    loss.backward()
    torch.optim.SGD([model.sensor_vit["stereo"].out.weight], lr=1e-2).step()
    model.eval()
    with torch.no_grad():
        changed = model(rgb, state, extras={"stereo": stereo})
        untouched = model(rgb, state, extras={"stereo": torch.zeros_like(stereo)})
    assert not torch.allclose(changed, untouched, atol=1e-6)
