"""Experiment config loading: defaults, overrides, and errors on typos."""

from __future__ import annotations

import pytest

from sensor_sim.config import ConfigError, ExperimentConfig, load_config, to_dict
from sensor_sim.paths import repo_path


def test_shipped_configs_load():
    experiment = load_config(repo_path("configs", "experiments", "place-t-sensor-comparison.yaml"))
    assert experiment == ExperimentConfig()  # the file spells out every default
    smoke = load_config(repo_path("configs", "smoke.yaml"))
    assert smoke.name == "smoke" and smoke.scenes == ("kitchen1",) and smoke.sensors.spp == 1


def test_overrides_are_typed():
    config = load_config(None, ["train.steps=5", "sensors.stereo_parallel=true", "eval.conditions=[all]"])
    assert config.train.steps == 5
    assert config.sensors.stereo_parallel is True
    assert config.eval.conditions == ("all",)


@pytest.mark.parametrize(
    "override, message",
    [
        ("train.stepz=3", "unknown key"),
        ("train.steps=fast", "integer"),
        ("sensors.stereo_parallel=1", "true or false"),
        ("bogus", "key=value"),
    ],
)
def test_bad_overrides_fail_loudly(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(None, [override])


def test_round_trip_through_plain_dicts():
    config = load_config(None, ["scenes=[kitchen1]"])
    plain = to_dict(config)
    assert plain["scenes"] == ["kitchen1"]
    assert plain["policy"]["type"] == "act"


def test_one_policy_type_can_have_its_own_training_recipe():
    config = load_config(None, ["train.steps=500", "train.policies={smolvla: {steps: 100, batch_size: 64}}"])
    assert (config.recipe("smolvla").steps, config.recipe("smolvla").batch_size) == (100, 64)
    assert config.recipe("smolvla").lr == config.train.lr
    assert config.recipe("act").steps == config.recipe().steps == 500


@pytest.mark.parametrize("value", ["{act: {step: 5}}", "{act: {steps: 0}}", "{act: {steps: fast}}", "{act: 5}"])
def test_a_wrong_training_recipe_is_refused(value):
    with pytest.raises(ConfigError):
        load_config(None, [f"train.policies={value}"])
