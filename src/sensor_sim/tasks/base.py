"""Task interface: what success means and who demonstrates it.

A task supplies a success predicate on the final object pose and a scripted
expert that maps one simulator packet to one action. Collected episodes are
labelled by the expert; evaluation scores the policy with the predicate.

To add a task, create ``sensor_sim/tasks/<name>/`` and register it:

    from sensor_sim.tasks.base import TASKS, Task

    @TASKS.register("stack_cubes")
    class StackCubes(Task): ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sensor_sim.utils.registry import Registry


class Task(ABC):
    name: str

    @abstractmethod
    def success(self, pose: dict) -> bool:
        """True when the final pose (``backend.predicate_pose()``) satisfies the task."""

    @abstractmethod
    def expert_action(self, packet: dict) -> np.ndarray:
        """One scripted action for this packet; used as the training label."""

    def position_error_m(self, pose: dict) -> float:
        return float(np.linalg.norm(np.asarray(pose["position"]) - np.asarray(pose["goal"])))

    def metrics(self, pose: dict) -> dict[str, float]:
        """Continuous scores of the final pose, reported next to ``success``."""
        return {"position_error_m": self.position_error_m(pose)}


TASKS: Registry[type[Task]] = Registry("task", builtins=("sensor_sim.tasks.place_t",))


def get_task(name: str) -> Task:
    return TASKS.get(name)()
