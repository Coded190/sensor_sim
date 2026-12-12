"""Assemble a closed loop from the experiment config: physics backend, robot, task and sensors."""

from __future__ import annotations

from sensor_sim.config import ExperimentConfig
from sensor_sim.robots.base import get_robot
from sensor_sim.runs import RunLayout
from sensor_sim.scenes.placement import load_placement
from sensor_sim.sim.base import SIMS
from sensor_sim.tasks.base import Task, get_task


def make_env(config: ExperimentConfig, scene: str, *, backend: str | None = None):
    """A launched physics backend for ``scene``. ``backend`` overrides ``config.sim.type``."""
    robot = get_robot(config.robot.type)
    entry = SIMS.get(backend or config.sim.type)
    room = dict(load_placement(scene))
    room["start_jitter_xy_m"] = float(config.task.start_jitter_xy_m)
    room["start_jitter_yaw_rad"] = float(config.task.start_jitter_yaw_rad)
    return entry.build(scene, room, robot)


def make_task(config: ExperimentConfig) -> Task:
    return get_task(config.task.type)


def make_sensor_session(config: ExperimentConfig, scene: str, *, spp: int | None = None, run: RunLayout | None = None):
    """The sensor backend for ``scene``; ``spp`` overrides ``config.sensors.spp``."""
    from sensor_sim.sensors.base import SENSOR_BACKENDS, SENSORS

    build = SENSOR_BACKENDS.get(config.sensors.renderer)
    session = build(
        scene,
        spp=int(spp if spp is not None else config.sensors.spp),
        sensors=config.sensors,
        seed=config.seed,
        frames_dir=None if run is None else run.frames(scene),
    )
    if config.sensors.extra:
        session.extra_sensors = {name: SENSORS.get(name)() for name in config.sensors.extra}
    return session


def needs_isaac(config: ExperimentConfig, backend: str | None = None) -> bool:
    return SIMS.get(backend or config.sim.type).needs_isaac
