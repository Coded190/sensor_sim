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
    room["hand_jitter_xyz_m"] = float(config.task.hand_jitter_xyz_m)
    room["hand_jitter_yaw_rad"] = float(config.task.hand_jitter_yaw_rad)
    if config.task.sampler:
        from sensor_sim.paths import data_root
        from sensor_sim.scenes.bundle import bundle_meshes
        from sensor_sim.sim.base import room_pose
        from sensor_sim.sim.directional import OFFSET, SHARED, VERSION, validate_support

        if (
            scene != "kitchen1"
            or config.task.sampler not in (VERSION, SHARED, OFFSET)
            or any(
                room[key]
                for key in ("start_jitter_xy_m", "start_jitter_yaw_rad", "hand_jitter_xyz_m", "hand_jitter_yaw_rad")
            )
            or config.task.start_view
        ):
            raise ValueError("reason=invalid_sampler_settings")
        validate_support(bundle_meshes(data_root(), scene), room_pose(room)["base"])
        room["directional"] = config.task.sampler
        from sensor_sim.scenes.reduced import CELLS, WIDTH

        if config.sensors.challenge in CELLS:
            room["outline_width_m"] = WIDTH
    if config.task.start_view:
        from sensor_sim.robots.franka.control import panda_model
        from sensor_sim.robots.franka.placement import base_matrix
        from sensor_sim.sim.start_pose import view_joints

        # The scene check keeps the authored T yaw within 1 deg of the goal yaw.
        room["joints_rad"] = view_joints(
            panda_model(),
            room["joints_rad"],
            base_matrix(room["base_position_m"], float(room["base_yaw_rad"])),
            room["t_position_m"],
            float(room["goal_yaw_rad"]),
        ).tolist()
    return entry.build(scene, room, robot)


def make_task(config: ExperimentConfig) -> Task:
    return get_task(config.task.type)


def make_sensor_session(
    config: ExperimentConfig, scene: str, *, spp: int | None = None, run: RunLayout | None = None, job: str = ""
):
    """The sensor backend for ``scene``; ``spp`` overrides ``config.sensors.spp``. ``job`` names its frame folder."""
    from sensor_sim.sensors.base import SENSOR_BACKENDS, SENSORS

    build = SENSOR_BACKENDS.get(config.sensors.renderer)
    session = build(
        scene,
        spp=int(spp if spp is not None else config.sensors.spp),
        sensors=config.sensors,
        seed=config.seed,
        frames_dir=None if run is None else run.frames(scene, job),
    )
    if config.sensors.extra:
        session.extra_sensors = {name: SENSORS.get(name)() for name in config.sensors.extra}
    return session


def needs_isaac(config: ExperimentConfig, backend: str | None = None) -> bool:
    return SIMS.get(backend or config.sim.type).needs_isaac
