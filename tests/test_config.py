"""Experiment config loading: defaults, overrides, and errors on typos."""

from __future__ import annotations

import pytest

from sensor_sim.config import ConfigError, ExperimentConfig, load_config, replace, to_dict
from sensor_sim.paths import repo_path


def test_new_act_baseline_uses_matched_render_settings():
    control = load_config(repo_path("configs", "experiments", "kitchen1-control.yaml"))
    assert control.policy.type == "act"
    for config in (ExperimentConfig(), control):
        assert (config.sensors.film_px, config.sensors.spp) == (128, 32)
        assert (config.eval.target_film_px, config.eval.target_spp) == (0, 0)


def test_shipped_configs_load():
    experiment = load_config(repo_path("configs", "experiments", "place-t-sensor-comparison.yaml"))
    # The file spells out every default except the film, which stays at its historical 512 px, and the depth and
    # room material, pinned to what the comparison rendered (defaults changed 2026-12-18).
    assert experiment == replace(
        ExperimentConfig(),
        sensors={
            "film_px": 512,
            "max_depth": 0,
            "room_material": "diffuse",
            "event_subframes": 1,
            "event_response": "linlog",
            "itof_model": "samples",
            "itof_frequencies_mhz": ("20",),
            "camera_pixels": "film",
            "rgb_exposure_ms": 0.0,
            "imu_model": "visionsim",
            "arm_material": "diffuse",
        },
    )
    smoke = load_config(repo_path("configs", "smoke.yaml"))
    assert smoke.name == "smoke" and smoke.scenes == ("kitchen1",) and smoke.sensors.spp == 1


# Film width in px and samples per pixel of every shipped config. A config that relied on a default
# would silently render differently when the default changes, as film_px did from 512 to 128.
RENDER_PINS = {
    "experiments/kitchen1-control.yaml": (128, 32),
    "experiments/kitchen1-directional.yaml": (256, 32),
    "experiments/kitchen1-raised.yaml": (256, 64),
    "experiments/place-t-profile.yaml": (256, 32),
    "experiments/place-t-sensor-comparison.yaml": (512, 32),
    "experiments/push-t-kitchen1-prelim.yaml": (256, 32),
    "experiments/push-t-kitchen1-rq1-act.yaml": (256, 32),
    "smoke.yaml": (128, 1),
}


def test_every_config_pins_its_render_settings():
    import yaml

    root = repo_path("configs")
    shipped = [*root.glob("experiments/*.yaml"), *root.glob("*.yaml")]  # configs/registry holds no experiments
    assert {str(p.relative_to(root)) for p in shipped} == set(RENDER_PINS)
    for name, expected in RENDER_PINS.items():
        sensors = yaml.safe_load((root / name).read_text())["sensors"]
        assert {"film_px", "spp"} <= set(sensors), name
        config = load_config(root / name)
        assert (config.sensors.film_px, config.sensors.spp) == expected, name


def test_overrides_are_typed():
    config = load_config(None, ["train.steps=5", "sensors.stereo_parallel=true", "eval.conditions=[all]"])
    assert config.train.steps == 5
    assert config.sensors.stereo_parallel is True
    assert config.eval.conditions == ("all",)


@pytest.mark.parametrize(
    "override, message",
    [
        ("train.stepz=3", "unknown key"),
        ("train.steps=approximate", "integer"),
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


@pytest.mark.parametrize("value", ["{act: {step: 5}}", "{act: {steps: 0}}", "{act: {steps: approximate}}", "{act: 5}"])
def test_a_wrong_training_recipe_is_refused(value):
    with pytest.raises(ConfigError):
        load_config(None, [f"train.policies={value}"])
