"""Scene source interface.

A scene source turns some authoring format (a Blender layout today; a
procedural generator or USD stage later) into a scene bundle: the manifest and
PLY geometry under ``<data>/scenes/<room>/bundle`` that every physics backend
and renderer reads (see ``sensor_sim.scenes.bundle``). Downstream code only
depends on the bundle format, never on the source.

To add a source, create ``sensor_sim/scenes/sources/<name>/`` and register it:

    from sensor_sim.scenes.base import SCENE_SOURCES, SceneSource

    @SCENE_SOURCES.register("procedural_kitchen")
    class ProceduralKitchen(SceneSource):
        def export(self, scene: str) -> Path: ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from sensor_sim.utils.registry import Registry


class SceneSource(ABC):
    name: str

    def build(self, scene: str) -> Path:
        raise NotImplementedError(f"{self.name} does not support building layouts")

    def read(self, scene: str) -> None:
        raise NotImplementedError(f"{self.name} does not support reading layout markers")

    def fit_check(self, scene: str, out_dir: Path) -> Path:
        raise NotImplementedError(f"{self.name} does not support rendering arm fit")

    @abstractmethod
    def export(self, scene: str) -> Path:
        """Write the bundle for ``scene`` and return the bundle directory."""


SCENE_SOURCES: Registry[type[SceneSource]] = Registry(
    "scene source", builtins=("sensor_sim.scenes.sources.blender_layout",)
)
