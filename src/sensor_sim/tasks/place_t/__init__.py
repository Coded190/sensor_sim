"""place_t: push a T-shaped block onto a goal outline on a support surface."""

from __future__ import annotations

import numpy as np

from sensor_sim.tasks.base import TASKS, Task


@TASKS.register("place_t")
class PlaceT(Task):
    name = "place_t"

    def success(self, pose: dict) -> bool:
        from sensor_sim.tasks.place_t.task import place_t_episode_success

        return place_t_episode_success(pose)

    def position_error_m(self, pose: dict) -> float:
        """Planar distance from the T origin to the goal; the task lives in the support plane."""
        return float(np.linalg.norm(np.asarray(pose["position"])[:2] - np.asarray(pose["goal"])[:2]))

    def metrics(self, pose: dict) -> dict[str, float]:
        from sensor_sim.tasks.place_t.task import place_t_metrics

        return place_t_metrics(pose)

    def expert_action(self, packet: dict) -> np.ndarray:
        from sensor_sim.tasks.place_t.expert import scripted_push

        return scripted_push(packet)
