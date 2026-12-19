"""Study settings: file keys, demo subsets, missing sensors, cross-version evals, challenges and their tables."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sensor_sim.config import ConfigError, load_config
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval import evaluate
from sensor_sim.eval.results import write_results
from sensor_sim.policies.encoders.modules import modality_keep
from sensor_sim.policies.factory import make_policy
from sensor_sim.runs import RunLayout
from sensor_sim.scenes.challenges import DIM_FACTOR, dim_lighting, surface_bsdf
from sensor_sim.sensors.camera_noise import FULL_WELL_E, CameraNoise
from test_encoders import _batch
from test_eval_sync import _Env, _Policy, _Session
from test_run_logs import TINY, _config, _demos, _eval


def _keys(*overrides: str) -> tuple[str, str]:
    config = load_config(None, list(overrides))
    return config.checkpoint_key, config.eval_key


def test_keys_name_every_setting_that_changes_the_result():
    assert _keys() == ("0", "0")
    assert _keys("train.seed=2") == ("2", "2")
    assert _keys("train.episodes=10") == ("0-demos10", "0-demos10")
    dropout = ("policy.options.modality_dropout=0.3", "policy.options.dropout_rgb=true")
    assert _keys(*dropout, "eval.drop_sensors=[itof]") == ("0-dropout0.3rgb", "0-dropout0.3rgb-without_itof")
    assert _keys("policy.version=approximate", "eval.version=physical") == ("0", "0-on_physical")
    assert _keys("policy.version=approximate", "eval.version=approximate") == ("0", "0")
    assert _keys("eval.challenge=camouflage") == ("0", "0-in_camouflage")


@pytest.mark.parametrize(
    "override", ["eval.version=real", "eval.drop_sensors=[lidar]", "sensors.challenge=fog", "eval.challenge=dim"]
)
def test_bad_study_settings_are_refused(override):
    with pytest.raises(ConfigError):
        load_config(None, [override])


def test_training_on_fewer_demos_uses_only_those(tmp_path, monkeypatch):
    from sensor_sim.training.trainer import train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    weights = []
    for name in ("plain", "third_demo_changed"):
        run = RunLayout(tmp_path / name)
        _demos(run.episodes("kitchen1"), 3)
        if name != "plain":  # must not reach the weights or the normalization statistics
            file = run.episodes("kitchen1") / "observations.npz"
            arrays = dict(np.load(file))
            count = len(arrays["physical_rgb"]) // 3
            for array in arrays.values():
                array[2 * count :] = 0.9
            np.savez(file, **arrays)
        torch.manual_seed(0)
        folder = train(_config("act", "train.episodes=2", "train.probe_every=0"), run, "kitchen1")
        assert folder.parent.name == "seed0-demos2"
        assert json.loads((folder / "metrics.json").read_text())["demos"] == 2
        weights.append(torch.load(folder / "model.pt"))
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])


def test_asking_for_more_demos_than_collected_fails(tmp_path):
    from sensor_sim.training.trainer import train

    run = RunLayout(tmp_path)
    _demos(run.episodes("kitchen1"), 2)
    with pytest.raises(ValueError, match="too_few_demos"):
        train(_config("act", "train.episodes=5"), run, "kitchen1")


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_a_missing_sensor_no_longer_changes_the_action(kind):
    torch.manual_seed(0)
    policy = make_policy(kind, condition="stereo_imu", **TINY[kind])
    policy.eval()
    batch = _batch(policy, steps=policy.n_obs_steps)
    changed = dict(batch)
    key = next(name for name in batch if name.endswith("stereo"))
    changed[key] = batch[key] + 1.0

    def act(inputs: dict) -> torch.Tensor:
        policy.reset(seed=0)
        with torch.no_grad():
            return policy.predict_action_chunk(inputs)

    assert not torch.allclose(act(batch), act(changed))
    policy.set_missing(("stereo",))
    assert torch.allclose(act(batch), act(changed))
    with pytest.raises(ValueError, match="sensor_not_read"):
        policy.set_missing(("itof",))


def test_rgb_is_dropped_only_when_asked():
    names = ("rgb", "itof")
    masks = modality_keep(4, names, 1.0, torch.device("cpu"))
    assert masks["rgb"].all() and not masks["itof"].any()
    assert not modality_keep(4, names, 1.0, torch.device("cpu"), drop_rgb=True)["rgb"].any()
    missing = modality_keep(4, names, 0.0, torch.device("cpu"), missing=frozenset({"rgb"}))
    assert not missing["rgb"].any() and missing["itof"].all()


def test_a_cross_version_eval_measures_the_other_sensors_and_keeps_its_own_file(tmp_path):
    config = load_config(
        None,
        ["sim.type=fake", "eval.mode=sync", "eval.steps=2", "eval.episodes=1", "policy.version=approximate"]
        + ["eval.version=physical", "policy.condition=s0_rgb"],
    )
    session = _Session()
    record = evaluate._evaluate(config, RunLayout(tmp_path), "kitchen1", _Policy(), _Env(), session)
    assert all(versions == ("physical",) for _, versions in session.measured)
    assert (record["version"], record["sensor_version"]) == ("approximate", "physical")
    assert RunLayout(tmp_path).eval_file("kitchen1", "approximate", "s0_rgb", "act", "0-on_physical").is_file()


def test_dim_scales_every_light_and_limits_the_exposure():
    lit = {"environment_radiance": 2.0, "panels": [{"radiance": 10.0, "width": 1.0}]}
    dim = dim_lighting(lit)
    assert dim["environment_radiance"] == pytest.approx(2.0 * DIM_FACTOR)
    assert dim["panels"] == [{"radiance": pytest.approx(10.0 * DIM_FACTOR), "width": 1.0}]
    assert lit["panels"][0]["radiance"] == 10.0

    image = np.full((200, 200, 3), 0.002)
    free, limited = CameraNoise(0), CameraNoise(0)
    limited.max_e_per_unit = 2000.0
    assert free(image, 0, "left").std() < 0.05 * image.mean()
    noisy = limited(image, 0, "left")
    assert limited.e_per_unit == 2000.0 and limited.adc_range_e < FULL_WELL_E
    # 4 electrons with 2 of read noise: sqrt(4 + 4) / 4 = 0.71. Clipping at 0 narrows it a little.
    assert 0.6 < noisy.std() / image.mean() < 0.75
    assert noisy.mean() == pytest.approx(image.mean(), rel=0.05)


def test_camouflage_copies_the_surface_color_and_refuses_glass():
    plain = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.4, 0.3]}}
    scene = {
        "top": {"type": "ply", "bsdf": {"type": "twosided", "bsdf": plain}},
        "glass": {"type": "ply", "bsdf": {"type": "dielectric"}},
    }
    assert surface_bsdf(scene, "top", np.zeros(3)) == plain
    with pytest.raises(ClosedLoopError, match="camouflage_needs_plain_diffuse"):
        surface_bsdf(scene, "glass", np.zeros(3))


def test_camouflage_reads_the_texture_under_the_t(tmp_path):
    from sensor_sim.scenes.bundle import write_colors, write_triangle_ply

    corners = np.array([[-1, -1, 0.5], [1, -1, 0.5], [1, 1, 0.5], [-1, 1, 0.5]], dtype=float)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=float)  # v counts from the top
    write_triangle_ply(tmp_path / "top.ply", corners, np.array([[0, 1, 2], [0, 2, 3]]), None, uv)
    image = np.zeros((64, 64, 3), dtype=np.float32)
    image[:, :32] = (0.5, 0.2, 0.1)  # the half at x < 0
    (tmp_path / "scenes" / "room" / "bundle").mkdir(parents=True)
    texture = write_colors(tmp_path, "room", {"top": image}).parent / "textures" / "top.jpg"
    bsdf = {"type": "diffuse", "reflectance": {"type": "bitmap", "filename": str(texture)}}
    scene = {"top": {"type": "ply", "filename": str(tmp_path / "top.ply"), "bsdf": {"type": "twosided", "bsdf": bsdf}}}
    left = surface_bsdf(scene, "top", np.array([-0.5, 0.0, 0.5]))["reflectance"]["value"]
    np.testing.assert_allclose(left, [0.5, 0.2, 0.1], atol=0.02)
    assert max(surface_bsdf(scene, "top", np.array([0.5, 0.0, 0.5]))["reflectance"]["value"]) < 0.02


def _study(run: RunLayout, condition: str, version: str, key: str, coverage: list[float], **study) -> None:
    """Move a main eval file to a study's file name and add its settings."""
    main = run.eval_file("kitchen1", version, condition, "act", 0)
    saved = main.read_text()
    _eval(run, "act", condition, version, coverage)
    record = json.loads(main.read_text())
    record["study"] = {"train_seed": 0, "demos": 0, "modality_dropout": 0.0, "dropped": [], "challenge": "", **study}
    run.eval_file("kitchen1", version, condition, "act", key).write_text(json.dumps(record))
    main.write_text(saved)


def test_study_tables_pair_each_row_with_its_own_reference(tmp_path):
    run = RunLayout(tmp_path)
    _eval(run, "act", "s0_rgb", "physical", [0.4, 0.6, 0.8])
    _eval(run, "act", "s0_rgb", "approximate", [0.9, 0.9, 0.9])
    _eval(run, "act", "itof", "physical", [0.5, 0.7, 0.9])
    write_results(load_config(None, ["scenes=[kitchen1]"]), run)
    assert "# Studies" not in (run.report / "results.md").read_text()

    _study(run, "s0_rgb", "approximate", "0-on_physical", [0.2, 0.4, 0.6])
    _study(run, "itof", "physical", "0-without_itof", [0.1, 0.3, 0.5], dropped=["itof"])
    _study(run, "itof", "physical", "0-in_camouflage", [0.5, 0.7, 0.9], challenge="camouflage")
    _study(run, "s0_rgb", "physical", "0-in_camouflage", [0.0, 0.2, 0.4], challenge="camouflage")
    _study(run, "itof", "physical", "0-demos10", [0.3, 0.5, 0.7], demos=10)
    _study(run, "s0_rgb", "physical", "1", [0.6, 0.8, 1.0], train_seed=1)
    _study(run, "itof", "physical", "1", [0.5, 0.7, 0.9], train_seed=1)
    write_results(load_config(None, ["scenes=[kitchen1]"]), run)
    payload = json.loads((run.report / "results.json").read_text())
    assert len(payload["cells"]) == 3  # study files stay out of the main table
    tables = payload["studies"]["tables"]
    changes = {name: [round(row["coverage_change"], 6) for row in rows] for name, rows in tables.items()}
    assert changes["cross"] == [-0.2]  # against the policy trained on physical, not against its own approximate eval
    assert changes["drop"] == [-0.4]
    assert sorted(changes["camouflage"]) == [-0.4, 0.0]
    assert changes["camouflage_gain"] == [0.5]
    assert changes["samples"] == [-0.2] and changes["samples_gain"] == []
    seeds = {row["condition"]: row for row in payload["studies"]["seeds"]}
    assert seeds["itof"]["gain_by_training_seed"] == pytest.approx([0.1, -0.1])
    text = (run.report / "results.md").read_text()
    assert "| act | itof | physical | 2 | 2/6" in text and "+10, -10" in text


@pytest.mark.parametrize(
    "suffix,field,table", [("dropout0.3", {"modality_dropout": 0.3}, "dropout"), ("demos5", {"demos": 5}, "samples")]
)
def test_control_is_same_training_seed(tmp_path, suffix, field, table):
    run = RunLayout(tmp_path)
    _eval(run, "act", "itof", "physical", [0.8])
    _study(run, "itof", "physical", "1", [0.2], train_seed=1)
    _study(run, "itof", "physical", "1-" + suffix, [0.5], train_seed=1, **field)
    write_results(load_config(None, ["scenes=[kitchen1]"]), run)
    row = json.loads((run.report / "results.json").read_text())["studies"]["tables"][table][0]
    assert row["coverage_change"] == pytest.approx(0.3)
    assert row["train_seed"] == 1


def test_room_and_challenge_labels(tmp_path):
    run = RunLayout(tmp_path)
    _eval(run, "act", "s0_rgb", "physical", [0.8])
    _study(run, "s0_rgb", "physical", "0-room_diningroom-123456789012", [0.3])
    _study(run, "s0_rgb", "physical", "0-in_light-transition", [0.5], challenge="light-transition")
    write_results(load_config(None, ["scenes=[kitchen1]"]), run)
    payload = json.loads((run.report / "results.json").read_text())["studies"]
    assert payload["tables"]["room"][0]["target_room"] == "diningroom"
    assert "light-transition" in (run.report / "results.md").read_text()
    assert not payload["tables"]["cross"]
