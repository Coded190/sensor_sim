"""Regression checks for paired reports, split identity and ACT validity."""

import importlib.util
import json

import pytest
import torch

from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.results import cell_result, paired
from sensor_sim.paths import repo_path
from sensor_sim.policies.base import ACTION, OBS_STATE
from sensor_sim.policies.encoders.data import ACTION_IS_PAD, FRAMES
from sensor_sim.policies.factory import make_policy
from sensor_sim.runs import RunLayout
from sensor_sim.training.identity import check_act_checkpoint, split_identity
from test_encoders import TINY, _batch
from test_run_logs import _eval


@pytest.fixture
def recovery():
    spec = importlib.util.spec_from_file_location(
        "recovery", repo_path("scripts", "experiments", "polarizing_camouflage.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def starts():
    return [{"seed": 10000 + i, "success": 0, "coverage": 0.2} for i in range(30)]


def test_producer_and_summary(recovery, tmp_path):
    records = {}
    for cond, drop in recovery.RECIPES:
        for removed in [False, True] if cond == "stokes" else [False]:
            rows = starts()
            if removed and drop:
                rows[0].update(success=1, coverage=1.0)
            records[recovery.ROLES[cond, drop, removed]] = {"episodes": rows}
    output = tmp_path / "paired.json"
    data = dict.fromkeys(range(3), records)
    recovery.summarize(data, output)
    row = json.loads(output.read_text())["seeds"][0]["comparisons"]["dropout_gain_without_polarization"]
    assert row["recoveries"] == 1 and row["success"]["delta_pp"] == pytest.approx(100 / 30)
    del records["polarization_removed"]
    with pytest.raises(ValueError, match="roles"):
        recovery.summarize(data, output)


@pytest.mark.parametrize("bad", [{"seed": 10001}, {"seed": 8888}, {"success": 2}, {"coverage": float("nan")}])
def test_bad_rows(recovery, bad):
    rows = starts()
    rows[0].update(bad)
    with pytest.raises(ValueError, match="source"):
        recovery.validated(rows, "source")


def test_split_identity(tmp_path):
    rows = [dict(episode=1, seed=3)]
    path = tmp_path / "transitions.json"
    path.write_text(json.dumps([dict(episode=7, seed=3)]))
    with pytest.raises(ClosedLoopError, match="overlapping"):
        split_identity(rows, tmp_path)
    path.write_text(json.dumps([dict(episode=1, seed=4)]))
    split = split_identity(rows, tmp_path)
    assert split["validation"] == [4] and split["training"] == [3] and split["status"] == "verified"
    assert split["sha256"] != split_identity([dict(seed=5)], tmp_path)["sha256"]
    with pytest.raises(ClosedLoopError, match="unverifiable"):
        split_identity([{}], tmp_path)
    with pytest.raises(ClosedLoopError, match="version_mismatch"):
        check_act_checkpoint({}, path)


def test_strict_start_pairing(tmp_path):
    with pytest.raises(ValueError, match="Unpaired"):
        paired({"coverage_by_seed": {"1": 1}}, {"coverage_by_seed": {"1": 1, "2": 2}})
    run = RunLayout(tmp_path)
    _eval(run, "act", "stokes", "physical", [0.1, 0.4])
    key = ("kitchen1", "physical", "stokes", "act", 0)
    path = run.eval_file(*key)
    data = json.loads(path.read_text())
    data["episodes"][0]["seed"] = 10001
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        cell_result(run, "kitchen1", "act", "stokes", "physical", 0)


def test_act_padding_invariant():
    torch.manual_seed(1)
    policy = make_policy("act", condition="s0_rgb", **TINY["act"]).train()
    batch = _batch(policy)
    action = batch[ACTION]
    mask = torch.zeros_like(action[..., 0], dtype=torch.bool)
    mask[0, 3:] = True
    batch[ACTION_IS_PAD] = mask
    data = {FRAMES + k: batch[k][:, 0] for k in policy.frame_keys}

    def measure():
        policy.prepare_training({**data, **batch})
        torch.manual_seed(10)
        pred, mu, var = policy.model(policy.inputs(batch), policy.normalize_action(action), pad=mask)
        torch.manual_seed(10)
        loss, _ = policy(batch)
        return pred[~mask], mu, var, loss

    original = measure()
    stats = policy.stats()
    action[mask] = 123
    changed = measure()
    assert stats == policy.stats()
    for a, b in zip(original, changed, strict=True):
        torch.testing.assert_close(a, b)
    changed[-1].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())
    state = batch[OBS_STATE][:, -1]
    mu = policy.model.latent(state, action, mask)[1]
    action[0, 1] += 3
    assert not torch.allclose(mu, policy.model.latent(state, action, mask)[1])
    torch.testing.assert_close(
        policy.model.latent(state, action)[1], policy.model.latent(state, action, torch.zeros_like(mask))[1]
    )
    policy.eval()
    assert torch.equal(policy.model(policy.inputs(batch))[0], policy.model(policy.inputs(batch), action, pad=mask)[0])


def test_sample_controls_require_same_validation_and_nested_training():
    main = {"coverage_by_seed": {"1": 0.4}, "split_sha256": "full", "split": {"training": [1, 2], "validation": [3]}}
    small = {**main, "split_sha256": "subset", "split": {"training": [1], "validation": [3]}}
    assert paired(small, main, intervention="samples")["n"] == 1
    with pytest.raises(ValueError, match="split_sha256"):
        paired(small, main)
    small["split"]["validation"] = [4]
    with pytest.raises(ValueError, match="subset"):
        paired(small, main, intervention="samples")


def test_polarizing_override_requires_matching_identity(tmp_path):
    run = RunLayout(tmp_path)
    _eval(run, "act", "stokes", "physical", [0.9])
    path = run.eval_file("kitchen1", "physical", "stokes", "act", 0)
    data = json.loads(path.read_text())
    data["provenance"] = {"target": {"scene_sha256": "a"}}
    path.write_text(json.dumps(data))
    for digest, expected in (("a", "polarizing-camouflage"), ("b", "nominal")):
        (tmp_path / "follow-up.json").write_text(
            json.dumps({"material": {"type": "pplastic"}, "provenance": {"scene_sha256": digest}})
        )
        assert cell_result(run, "kitchen1", "act", "stokes", "physical", 0)["scenario"] == expected
