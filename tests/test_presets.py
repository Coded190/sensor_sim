"""Render presets on the command line, and legacy configs left unchanged."""

from pathlib import Path

import pytest
import yaml

from sensor_sim import presets
from sensor_sim.cli import _config, build_parser
from sensor_sim.config import ConfigError, load_config
from sensor_sim.paths import repo_path


def config(*argv):
    return _config(build_parser().parse_args(["eval", *argv]))


def test_named_presets_resolve():
    for name, expected in (
        ("development", (128, 32, "physical", 0)),
        ("historical", (256, 64, "physical", 0)),
        ("approximate", (128, 32, "approximate", 0)),
    ):
        c = config("--preset", name)
        assert (c.sensors.film_px, c.sensors.spp, c.policy.version, c.sensors.max_depth) == expected
    assert presets.overrides([128, 16, "physical", 4]) == [
        "sensors.film_px=128",
        "sensors.spp=16",
        "policy.version=physical",
        "sensors.max_depth=4",
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ("--preset", "reference"),
        ("--preset", "custom"),
        ("--preset", "developmnt"),
        ("--preset", "development", "--set", "sensors.spp=64"),
        ("--preset", "development", "--set", "sensors.max_depth=2"),
        ("--preset", "approximate", "--version", "physical"),
    ],
)
def test_bad_presets_fail_before_any_work(argv):
    with pytest.raises(ConfigError):
        config(*argv)


def test_unverified_values_are_refused():
    for case in ([128, 8, "physical", None], [384, 32, "physical", None], [128, 32, "physical", 3], [128, 32]):
        with pytest.raises(ConfigError):
            presets.resolve(case)


def test_unrelated_overrides_still_apply():
    c = config("--preset", "historical", "--set", "eval.episodes=3")
    assert (c.sensors.film_px, c.eval.episodes) == (256, 3)


def test_max_depth_is_validated():
    for bad in (-2, 65):
        with pytest.raises(ConfigError, match="max_depth"):
            load_config(None, [f"sensors.max_depth={bad}"])
    assert load_config(None, ["sensors.max_depth=-1"]).sensors.max_depth == -1


def test_legacy_configs_keep_their_values():
    """Every experiment YAML loads, keeps legacy depth, and resolves its pinned film and spp."""
    files = sorted(Path(repo_path("configs", "experiments")).glob("*.yaml"))
    assert files
    for path in files:
        raw = yaml.safe_load(path.read_text()) or {}
        c = load_config(path)
        assert c.sensors.max_depth == 0, path
        assert c.sensors.room_material == "diffuse", path  # B1 changed the default room, not these runs
        for key in ("film_px", "spp"):
            if key in (raw.get("sensors") or {}):
                assert getattr(c.sensors, key) == raw["sensors"][key], (path, key)


def test_collect_preset_selects_capture_stack():
    args = build_parser().parse_args(["collect", "--preset", "approximate"])
    assert _config(args).collect.versions == ("approximate",)
    args.overrides = ["collect.versions=physical"]
    with pytest.raises(ConfigError):
        _config(args)
