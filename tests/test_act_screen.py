"""Small tests of the ACT controls and the finite-domain proposal rule."""

import pytest
import torch
from scripts.experiments.fidelity_bo import domain, propose

from sensor_sim.policies.act.configuration_act import ACTConfig
from sensor_sim.policies.act.modeling_act import ACTPolicy


def test_proposals():
    cases = domain()[:6]
    bounds = dict(loss_pp=2.5, p95_ms=100, sensor_error=0.02)
    spec = dict(eligible=cases, context="toy", upper_bounds=bounds, observations=[])
    for i in range(len(cases)):
        result = propose(spec)
        assert result["case"] in cases
        if i >= 4:
            assert result["method"] == "constrained EI"
        values = dict(cost_s=10 + i, loss_pp=0, p95_ms=50, sensor_error=0.01)
        spec["observations"].append(
            dict(case=result["case"], context="toy", mean=values, se=dict.fromkeys(values, 0.001))
        )
    assert propose(spec) is None
    spec["observations"][0]["context"] = "different"
    with pytest.raises(ValueError):
        propose(spec)


@pytest.mark.parametrize("fusion", ["gated", "qu", "tokens", "shuffled"])
def test_modalities(fusion):
    config = ACTConfig(
        condition="stokes", fusion=fusion, dim_model=32, dim_feedforward=64, n_encoder_layers=1, n_vae_encoder_layers=1
    )
    p = ACTPolicy(config).eval()
    x = dict(state=torch.randn(2, 1, 8), rgb=torch.randn(2, 1, 3, 64, 64), polarization=torch.randn(2, 1, 3, 64, 64))
    with torch.no_grad():
        before = p.model(x)[0]
        assert before.shape == (2, 8, 5)
        x["polarization"][:, :, 0] += 1.0
        after = p.model(x)[0]
        if fusion == "qu":
            assert torch.equal(before, after)
        else:
            assert not torch.equal(before, after)
        if fusion == "gated":
            p.model.pol_gate.fill_(-100.0)
            y = p.model(x)[0]
            x["polarization"].zero_()
            assert torch.equal(y, p.model(x)[0])
        if fusion == "shuffled":
            p.get_buffer("donors").fill_(1)
            batch = {
                "observation.state": x["state"][:1],
                "observation.images.rgb": x["rgb"][:1],
                "observation.images.polarization": torch.zeros(1, 1, 3, 128, 128),
            }
            assert p.inputs(batch)["polarization"].mean() == 1


def test_stages():
    from scripts.experiments.act_scale import decision, next_quartets

    training = list(range(62000, 62104))
    splits = dict(
        train_pool=dict(kept=training, attempts=[]), probe_validation=dict(kept=[63000]), probe_test=dict(kept=[64000])
    )
    stage = next_quartets(dict(splits=splits), 208)
    assert stage["prefix"] == training and stage["needed"] == 104
    assert not any(set(q).intersection([62500, 62627, 62700, 62827]) for q in stage["candidates"])
    with pytest.raises(ValueError):
        next_quartets(dict(splits=splits), 416)

    def scores(n):
        return dict.fromkeys(("approach", "all", "push"), dict(mae=dict(x_mm=n, y_mm=n)))

    assert decision([(scores(2), scores(1))] * 3)["consider_100k"]
    assert not decision([(scores(2), scores(2))] * 3)["consider_100k"]
