"""place_t: push a T-shaped block onto a goal pose on a support surface, then release it."""

from __future__ import annotations

import numpy as np

from sensor_sim.tasks.base import TASKS, Task


@TASKS.register("place_t")
class PlaceT(Task):
    name = "place_t"

    def success(self, pose: dict) -> bool:
        from sensor_sim.tasks.place_t.task import place_t_episode_success

        return place_t_episode_success(pose)

    def expert_action(self, packet: dict) -> np.ndarray:
        from sensor_sim.tasks.place_t.expert import scripted_push

        return scripted_push(packet)
