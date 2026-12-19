"""Named render presets from ``configs/registry/parameter_constraints.yaml``.

A preset is a tuple (film px, spp, sensor stack, path depth). Depth ``null`` keeps the legacy depths (RGB unbounded,
Stokes 8); a number sets ``sensors.max_depth`` for every integrator. ``reference`` stays unavailable until plan P5.1
qualifies a converged setting, and ``custom`` needs an explicit tuple. Every value must be in the registry's verified
search space (depth in the registered pending candidates), so an unknown or unqualified value fails before any GPU
work.

    sensor-sim eval --preset development ...
"""

from __future__ import annotations

from typing import Any

import yaml

from sensor_sim.config import ConfigError, ExperimentConfig, replace
from sensor_sim.registry import Registry, load_registry, registry_root, validate

RULES_FILE = "parameter_constraints.yaml"
UNQUALIFIED = ("reference", "custom")
KEYS = ("sensors.film_px", "sensors.spp", "policy.version", "sensors.max_depth")


def load_rules() -> dict:
    rules = yaml.safe_load((registry_root() / RULES_FILE).read_text(encoding="utf-8"))
    if not isinstance(rules, dict) or set(rules) != {"schema", "presets", "pilot"} or rules["schema"] != 1:
        raise ConfigError(f"{RULES_FILE}: expected schema 1 with presets and pilot")
    return rules


def resolve(value: Any, registry: Registry | None = None, rules: dict | None = None) -> list:
    """The checked tuple for a preset name or an explicit tuple."""
    registry = load_registry() if registry is None else registry
    rules = load_rules() if rules is None else rules
    if value in UNQUALIFIED:
        raise ConfigError(f"preset {value} requires qualification (reference, P5.1) or an explicit tuple (custom)")
    if isinstance(value, str):
        if value not in rules["presets"]:
            raise ConfigError(f"unknown preset {value}; choose from {', '.join(rules['presets'])}")
        value = rules["presets"][value]
    if type(value) is not list or len(value) != 4:
        raise ConfigError("a preset is [film px, spp, stack, depth or null]")
    verified = registry.search["verified"]
    for v, key, kind in zip(value[:3], ("render.film_px", "render.spp", "time.stack"), (int, int, str), strict=True):
        if type(v) is not kind or v not in verified[key]:
            raise ConfigError(f"{key}={v!r} is not in the verified search space {verified[key]}")
    depth = value[3]
    allowed = registry.search["pending"]["render.max_depth"]["values"]
    if depth is not None and (type(depth) is not int or depth not in allowed):
        raise ConfigError(f"render.max_depth={depth!r} is not a registered candidate {allowed}")
    return value


def overrides(value: Any, registry: Registry | None = None, rules: dict | None = None) -> list[str]:
    """``key=value`` strings that set the resolved preset."""
    px, spp, stack, depth = resolve(value, registry, rules)
    return [f"sensors.film_px={px}", f"sensors.spp={spp}", f"policy.version={stack}", f"sensors.max_depth={depth or 0}"]


def apply(config: ExperimentConfig, name: str, explicit: list[str] = ()) -> ExperimentConfig:
    """``config`` with the preset applied. An explicit override of a preset key is a conflict, not a silent win."""
    registry = load_registry()
    if errors := validate(registry):
        raise ConfigError(f"registry invalid: {errors[0]}")
    clash = sorted({item.split("=", 1)[0].strip() for item in explicit} & set(KEYS))
    if clash:
        raise ConfigError(f"--preset {name} conflicts with explicit {', '.join(clash)}")
    px, spp, stack, depth = resolve(name, registry)
    return replace(config, sensors={"film_px": px, "spp": spp, "max_depth": depth or 0}, policy={"version": stack})
