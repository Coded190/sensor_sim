"""Robot description interface (the "embodiment").

A robot is described by a ``RobotSpec``: where its URDF is, the joint order of
its proprioceptive state, and the layout of the action vector the policy
outputs. Physics backends and renderers read the spec; policies only see the
state and action layouts, so a new arm does not change policy code.

To add a robot, create ``sensor_sim/robots/<name>/`` and register a spec:

    from sensor_sim.robots.base import ROBOTS, RobotSpec

    @ROBOTS.register("my_arm")
    def my_arm() -> RobotSpec:
        return RobotSpec(name="my_arm", urdf=..., state_names=(...), action_names=(...))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sensor_sim.utils.registry import Registry


@dataclass(frozen=True)
class RobotSpec:
    name: str
    urdf: Path
    state_names: tuple[str, ...]  # proprioceptive state, in order
    action_names: tuple[str, ...]  # one policy action, in order
    end_effector_link: str


ROBOTS: Registry[Callable[[], RobotSpec]] = Registry("robot", builtins=("sensor_sim.robots.franka",))


def get_robot(name: str) -> RobotSpec:
    return ROBOTS.get(name)()
