"""Physics backend interface.

A backend owns the world state: robot joints, the manipulated object and
contact. Each control step the loop calls ``packet()`` for the current state,
renders sensors from it, and calls ``step(action)`` with the policy's action.

``packet()`` returns a dict with at least: ``snapshot_id``, ``physics_step``,
``time_s``, ``state`` and ``state_names`` (robot proprioception), ``hand_pose``
and ``pose_history`` (4x4 world poses), ``t_position``, ``t_yaw``, ``goal``,
``goal_yaw`` and ``mitsuba_snapshot`` (link and object poses for the renderer).

To add a backend (another simulator), create ``sensor_sim/sim/<name>/`` and
register a builder:

    from sensor_sim.sim.base import SIMS, BackendEntry

    SIMS.register("mujoco")(BackendEntry(build=build_mujoco_env, needs_isaac=False))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sensor_sim.robots.base import RobotSpec
from sensor_sim.utils.registry import Registry


class PhysicsBackend(Protocol):
    def reset(self, seed: int) -> dict: ...

    def packet(self) -> dict: ...

    def step(self, action: np.ndarray) -> dict: ...

    def get_state(self) -> dict:
        """Copy the state for restoration on the same initialized backend."""
        ...

    def set_state(self, state: dict) -> None:
        """Restore a snapshot from get_state without advancing physics."""
        ...

    def close(self) -> None:
        """Release simulator resources. Repeated calls are safe."""
        ...

    def predicate_pose(self) -> dict:
        """Final object pose for the task's success predicate."""
        ...


@dataclass(frozen=True)
class BackendEntry:
    # build(scene, room) -> launched backend; ``room`` is the scene's placement record.
    build: Callable[[str, dict, RobotSpec], PhysicsBackend]
    # True when the backend must run inside Isaac Sim's own interpreter.
    needs_isaac: bool = False


SIMS: Registry[BackendEntry] = Registry("physics backend", builtins=("sensor_sim.sim.fake", "sensor_sim.sim.isaac"))


def room_pose(room: dict) -> dict:
    """Constructor arguments shared by every backend, from a placement record."""
    from sensor_sim.robots.franka.placement import base_matrix

    return {
        "directional": room.get("directional", False),
        "goal": np.asarray(room["goal_position_m"], dtype=np.float64),
        "base": base_matrix(room["base_position_m"], float(room["base_yaw_rad"])),
        "joints": np.asarray(room["joints_rad"], dtype=np.float64),
        "t_position": np.asarray(room["t_position_m"], dtype=np.float64),
        "goal_yaw": float(room["goal_yaw_rad"]),
        "start_jitter_xy_m": float(room.get("start_jitter_xy_m", 0.0)),
        "start_jitter_yaw_rad": float(room.get("start_jitter_yaw_rad", 0.0)),
        "hand_jitter_xyz_m": float(room.get("hand_jitter_xyz_m", 0.0)),
        "hand_jitter_yaw_rad": float(room.get("hand_jitter_yaw_rad", 0.0)),
    }


def jittered_start(seed: int, position, yaw: float, xy_m: float, yaw_rad: float) -> tuple[np.ndarray, float]:
    """The T start for one episode: uniform within +-``xy_m`` per axis and +-``yaw_rad``, seeded by ``seed``.

    With both limits zero the authored start comes back unchanged. The stream
    is ``SeedSequence([seed, 1])`` so it does not share draws with other seeded RNGs.
    """
    start = np.asarray(position, dtype=np.float64).reshape(3).copy()
    if xy_m <= 0.0 and yaw_rad <= 0.0:
        return start, float(yaw)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    offset = rng.uniform(-1.0, 1.0, size=3) * np.array([xy_m, xy_m, yaw_rad])
    start[:2] += offset[:2]
    return start, float(yaw) + float(offset[2])
