"""Parameter registries (configs/registry): schema, references, and agreement with the code."""

from __future__ import annotations

import shutil

import pytest
import yaml

from sensor_sim.registry import (
    PARAMETER_FILES,
    load_registry,
    registry_root,
    search_space_size,
    validate,
)


def test_shipped_registry_validates_against_the_code():
    registry = load_registry()
    assert validate(registry) == []
    assert len(registry.parameters) > 100
    covered = {sensor for entry in registry.parameters.values() for sensor in entry["sensors"]}
    assert covered == {"rgb", "stereo", "polarization", "itof", "events", "imu"}


def test_development_and_historical_render_settings_are_recorded():
    registry = load_registry()
    assert registry.parameters["render.film_px"]["default"] == 128
    assert registry.parameters["render.spp"]["default"] == 32
    assert registry.search["historical_reference"] == {
        "render.film_px": 256,
        "render.spp": 64,
        "time.stack": "physical",
    }
    assert search_space_size(registry) == 3 * 6 * 2


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(registry_root(), tmp_path / "registry")
    return tmp_path / "registry"


def _edit(root, name, pid, **changes):
    path = root / name
    data = yaml.safe_load(path.read_text())
    entry = next(item for item in data["parameters"] if item["id"] == pid)
    for key, value in changes.items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.mark.parametrize(
    "name, pid, changes, message",
    [
        (PARAMETER_FILES[0], "render.spp", {"default": 64}, "sensors.spp = 32"),
        (PARAMETER_FILES[1], "rgb.full_well", {"default": 20000.0}, "FULL_WELL_E"),
        (PARAMETER_FILES[0], "render.spp", {"evidence": None}, "verified needs evidence"),
        (PARAMETER_FILES[0], "render.spp", {"depends_on": ["render.nope"]}, "unknown id render.nope"),
        (PARAMETER_FILES[0], "render.spp", {"kind": "integral"}, "kind="),
        (PARAMETER_FILES[0], "render.spp", {"default": 0}, "outside range"),
        (PARAMETER_FILES[1], "itof.frequency", {"source": "src/sensor_sim/nope.py::X"}, "does not exist"),
        (PARAMETER_FILES[1], "itof.frequency", {"source": "src/sensor_sim/sensors/methods.py::NOPE"}, "not found"),
        (PARAMETER_FILES[1], "events.subframes", {"default": None}, "needs default"),
    ],
)
def test_validator_rejects(copy, name, pid, changes, message):
    _edit(copy, name, pid, **changes)
    errors = validate(load_registry(copy))
    assert any(message in error for error in errors), errors


def test_search_space_admits_only_verified_parameters(copy):
    path = copy / "search_space.yaml"
    data = yaml.safe_load(path.read_text())
    data["verified"]["render.max_depth.rgb"] = [2, 8]
    path.write_text(yaml.safe_dump(data))
    errors = validate(load_registry(copy), check_code=False)
    assert any("render.max_depth.rgb has status implemented_unverified" in error for error in errors)


def test_duplicate_ids_are_rejected(copy):
    path = copy / PARAMETER_FILES[0]
    data = yaml.safe_load(path.read_text())
    data["parameters"].append(dict(data["parameters"][0]))
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="duplicate id"):
        load_registry(copy)


def test_meeting_inventory_does_not_promote_unverified_controls():
    from pathlib import Path
    from runpy import run_path

    module = run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiments/registry_tables.py"))
    registry = load_registry()
    for entry in registry.parameters.values():
        row = module["meeting_row"](entry, registry)
        assert row["status"] == entry["status"]
        assert all(row[field] for field in ("cost", "physical", "relevance", "range", *registry.backends))
        if "default" in entry and entry["default"] is not None:
            assert entry["default"] == row["default"]
