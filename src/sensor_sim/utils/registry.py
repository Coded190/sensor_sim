"""Name-to-implementation registries for the swappable parts of the simulator.

Each kind of component (robot, physics backend, scene source, sensor backend,
task, policy) has one ``Registry``. Implementations register themselves under a
short name, and experiment configs select them by that name:

    from sensor_sim.utils.registry import POLICIES

    @POLICIES.register("act")
    class ACTPolicy: ...

    POLICIES.get("act")      # -> ACTPolicy

Code outside this repository can add implementations through the
``sensor_sim.plugins`` entry-point group; ``load_plugins()`` imports each entry
point once, and importing the module is expected to call ``register``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from importlib import import_module
from importlib.metadata import entry_points
from typing import Generic, TypeVar

T = TypeVar("T")

PLUGIN_GROUP = "sensor_sim.plugins"


class RegistryError(KeyError):
    """An unknown name, or a name registered twice."""


class Registry(Generic[T]):
    """A named collection of one kind of component."""

    def __init__(self, kind: str, builtins: tuple[str, ...] = ()) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}
        # Modules whose import registers the built-in implementations. They are
        # imported on first lookup so that importing this module stays cheap.
        self._builtins = builtins
        self._loaded = False

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(item: T) -> T:
            if name in self._items and self._items[name] is not item:
                raise RegistryError(f"{self.kind} {name!r} is already registered")
            self._items[name] = item
            return item

        return decorator

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        for module in self._builtins:
            import_module(module)
        load_plugins()

    def get(self, name: str) -> T:
        self._load()
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none"
            raise RegistryError(f"unknown {self.kind} {name!r}; registered: {known}") from None

    def names(self) -> list[str]:
        self._load()
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        self._load()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())


_plugins_loaded = False


def load_plugins() -> None:
    """Import every ``sensor_sim.plugins`` entry point once."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for entry in entry_points(group=PLUGIN_GROUP):
        entry.load()
