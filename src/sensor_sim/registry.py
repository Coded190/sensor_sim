"""Rendering, sensor and backend parameter registries (``configs/registry``) and their validation.

Each entry describes one parameter: what it means, where the code sets it, its default and
whether it is verified. ``validate`` checks the schema, unique ids, references between entries,
and that each default equals the value the code actually uses (``config_path`` against the
resolved default config, ``constant`` against the imported module constant). Only verified
parameters may enter the search space.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from sensor_sim.paths import repo_path

REGISTRY_DIR = ("configs", "registry")
PARAMETER_FILES = ("rendering_parameters.yaml", "sensor_parameters.yaml")
BACKEND_FILE = "backend_capabilities.yaml"
SEARCH_FILE = "search_space.yaml"

KINDS = ("continuous", "integer", "ordinal", "categorical", "binary")
STATUSES = (
    "verified",  # applied, read back and its effect checked against evidence
    "implemented_unverified",  # the code uses it, but no check of its effect exists
    "backend_supported",  # a backend offers it; this repository does not expose it
    "experimental",  # an opt-in approximation that is off in the reference settings
    "proposed",  # needs new code
    "unsupported",  # no available backend offers it
    "unknown",
)
IMPLEMENTED = ("verified", "implemented_unverified", "experimental")
CHANGE_CLASSES = ("scene_semantics", "measurement", "execution")
RUNTIME = ("per_render", "per_episode", "per_run", "rebuild", "code_change", "none")
SENSORS = ("rgb", "stereo", "polarization", "itof", "events", "imu")
STACKS = ("physical", "approximate")
REQUIRED = ("id", "name", "category", "kind", "units", "status", "sensors", "change_class", "description")
OPTIONAL = (
    "source",
    "default",
    "runtime",
    "config_path",
    "constant",
    "range",
    "candidates",
    "backends",
    "stacks",
    "depends_on",
    "incompatible",
    "rebuild_scene",
    "reinit_renderer",
    "cost",
    "physical",
    "relevance",
    "validation",
    "references",
    "evidence",
    "verified",
    "notes",
)
KIND_TYPES = {"integer": (int,), "binary": (bool,), "continuous": (int, float)}
# Defaults that are not one value: set per material in the scene bundle, or measured at run time.
SENTINELS = ("per_material", "measured")


class RegistryError(ValueError):
    """A registry file breaks the schema or disagrees with the code."""


@dataclass(frozen=True)
class Registry:
    parameters: dict[str, dict]
    backends: dict[str, dict]
    capabilities: dict[str, dict]
    search: dict
    meta: dict[str, dict]


def registry_root() -> Path:
    return repo_path(*REGISTRY_DIR)


def _read(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RegistryError(f"{path.name}: expected a mapping at the top level")
    return data


def load_registry(root: Path | None = None) -> Registry:
    root = registry_root() if root is None else root
    parameters: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    for name in PARAMETER_FILES:
        data = _read(root / name)
        meta[name] = {key: value for key, value in data.items() if key != "parameters"}
        for entry in data.get("parameters") or []:
            if not isinstance(entry, dict) or "id" not in entry:
                raise RegistryError(f"{name}: every parameter needs an id, found {entry!r}")
            if entry["id"] in parameters:
                raise RegistryError(f"{name}: duplicate id {entry['id']}")
            parameters[entry["id"]] = {**entry, "_file": name}
    backend_data = _read(root / BACKEND_FILE)
    backends = {entry["id"]: entry for entry in backend_data.get("backends") or []}
    capabilities = {entry["id"]: entry for entry in backend_data.get("capabilities") or []}
    return Registry(parameters, backends, capabilities, _read(root / SEARCH_FILE), meta)


def _resolve(config: Any, path: str) -> Any:
    value = config
    for part in path.split("."):
        if not hasattr(value, part):
            raise RegistryError(f"config_path {path}: no field {part}")
        value = getattr(value, part)
    return value


def _import_constant(spec: str) -> Any:
    module, _, name = spec.partition(":")
    if not name:
        raise RegistryError(f"constant {spec}: expected module:NAME")
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise RegistryError(f"constant {spec}: {error}") from error


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _in_range(value: Any, bounds: Any) -> bool:
    if bounds is None or value is None:
        return True
    if isinstance(bounds, list) and len(bounds) == 2 and all(isinstance(v, (int, float)) for v in bounds):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return float(bounds[0]) <= float(value) <= float(bounds[1])
    return value in bounds


def _check_entry(entry: dict, registry: Registry, errors: list[str]) -> None:
    pid = entry["id"]
    missing = [key for key in REQUIRED if key not in entry]
    unknown = [key for key in entry if key not in REQUIRED and key not in OPTIONAL and key != "_file"]
    if missing:
        errors.append(f"{pid}: missing {','.join(missing)}")
    if unknown:
        errors.append(f"{pid}: unknown key(s) {','.join(unknown)}")
    for key, allowed in (("kind", KINDS), ("status", STATUSES), ("change_class", CHANGE_CLASSES)):
        if entry.get(key) not in allowed:
            errors.append(f"{pid}: {key}={entry.get(key)!r} not in {allowed}")
    if entry.get("runtime") is not None and entry["runtime"] not in RUNTIME:
        errors.append(f"{pid}: runtime={entry['runtime']!r} not in {RUNTIME}")
    for sensor in entry.get("sensors") or []:
        if sensor not in SENSORS:
            errors.append(f"{pid}: unknown sensor {sensor}")
    for stack in entry.get("stacks") or []:
        if stack not in STACKS:
            errors.append(f"{pid}: unknown stack {stack}")
    for backend in entry.get("backends") or []:
        if backend not in registry.backends:
            errors.append(f"{pid}: unknown backend {backend}")
    for key in ("depends_on", "incompatible"):
        for other in entry.get(key) or []:
            if other not in registry.parameters:
                errors.append(f"{pid}: {key} names unknown id {other}")
    status = entry.get("status")
    if status in IMPLEMENTED:
        for key in ("source", "default", "runtime"):
            if key not in entry:
                errors.append(f"{pid}: status {status} needs {key}")
    if status == "verified":
        if not entry.get("evidence"):
            errors.append(f"{pid}: verified needs evidence")
        if not isinstance(entry.get("verified"), date):
            errors.append(f"{pid}: verified needs a date")
    default = entry.get("default")
    kind_types = KIND_TYPES.get(str(entry.get("kind")))
    if default in SENTINELS:
        default = None
    if default is not None and kind_types and not isinstance(default, kind_types):
        errors.append(f"{pid}: default {default!r} does not match kind {entry.get('kind')}")
    if entry.get("kind") in ("integer", "continuous") and isinstance(default, bool):
        errors.append(f"{pid}: boolean default for a numeric kind")
    if not _in_range(default, entry.get("range")):
        errors.append(f"{pid}: default {default!r} outside range {entry.get('range')!r}")
    for candidate in entry.get("candidates") or []:
        if not _in_range(candidate, entry.get("range")):
            errors.append(f"{pid}: candidate {candidate!r} outside range {entry.get('range')!r}")
    source = entry.get("source")
    if source:
        path, _, symbol = str(source).partition("::")
        file = repo_path(path)
        if not file.is_file():
            errors.append(f"{pid}: source file {path} does not exist")
        elif symbol and symbol.split(".")[-1] not in file.read_text(encoding="utf-8"):
            errors.append(f"{pid}: symbol {symbol} not found in {path}")


def _check_code_defaults(registry: Registry, errors: list[str]) -> None:
    from sensor_sim.config import load_config

    config = load_config()
    for pid, entry in registry.parameters.items():
        if entry.get("config_path"):
            try:
                actual = _resolve(config, entry["config_path"])
            except RegistryError as error:
                errors.append(f"{pid}: {error}")
                continue
            if not _same(actual, entry.get("default")):
                errors.append(f"{pid}: default {entry.get('default')!r} but {entry['config_path']} = {actual!r}")
        if entry.get("constant"):
            try:
                actual = _import_constant(entry["constant"])
            except RegistryError as error:
                errors.append(f"{pid}: {error}")
                continue
            if not _same(actual, entry.get("default")):
                errors.append(f"{pid}: default {entry.get('default')!r} but {entry['constant']} = {actual!r}")


def _check_backends(registry: Registry, errors: list[str]) -> None:
    for bid, backend in registry.backends.items():
        for key in ("name", "integration", "version"):
            if key not in backend:
                errors.append(f"backend {bid}: missing {key}")
    for cid, row in registry.capabilities.items():
        for bid, cell in (row.get("support") or {}).items():
            if bid not in registry.backends:
                errors.append(f"capability {cid}: unknown backend {bid}")
            if not isinstance(cell, dict) or cell.get("backend") not in STATUSES:
                errors.append(f"capability {cid}/{bid}: backend status must be one of {STATUSES}")
            elif cell.get("repository") not in STATUSES:
                errors.append(f"capability {cid}/{bid}: repository status must be one of {STATUSES}")
        for pid in row.get("parameters") or []:
            if pid not in registry.parameters:
                errors.append(f"capability {cid}: unknown parameter {pid}")


def _check_search(registry: Registry, errors: list[str]) -> None:
    for pid, values in (registry.search.get("verified") or {}).items():
        entry = registry.parameters.get(pid)
        if entry is None:
            errors.append(f"search verified: unknown id {pid}")
            continue
        if entry.get("status") != "verified":
            errors.append(f"search verified: {pid} has status {entry.get('status')}, not verified")
        for value in values:
            if not _in_range(value, entry.get("range")):
                errors.append(f"search verified: {pid} value {value!r} outside range")
    for pid, item in (registry.search.get("pending") or {}).items():
        if pid not in registry.parameters:
            errors.append(f"search pending: unknown id {pid}")
        if not isinstance(item, dict) or not item.get("values") or not item.get("blocker"):
            errors.append(f"search pending: {pid} needs values and blocker")


def validate(registry: Registry | None = None, *, check_code: bool = True) -> list[str]:
    """All problems found, or an empty list."""
    registry = load_registry() if registry is None else registry
    errors: list[str] = []
    for entry in registry.parameters.values():
        _check_entry(entry, registry, errors)
    _check_backends(registry, errors)
    _check_search(registry, errors)
    if check_code:
        _check_code_defaults(registry, errors)
    return errors


def search_space_size(registry: Registry, *, include_pending: bool = False) -> int:
    """Configurations in the Cartesian product, before constraints."""
    size = 1
    for values in (registry.search.get("verified") or {}).values():
        size *= len(values)
    if include_pending:
        for item in (registry.search.get("pending") or {}).values():
            size *= len(item["values"])
    return size
