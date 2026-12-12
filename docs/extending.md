# Extending sensor_sim

Each swappable part has an interface in a `base.py`, a registry, and one folder
per implementation. Registering an implementation is enough for the config and
`sensor-sim list` to find it; no other file changes. `tests/test_contracts.py`
runs the same checks on every registered implementation, so a new one is tested
as soon as it is registered.

Code outside this repository can register too: expose a module through the
`sensor_sim.plugins` entry-point group in its `pyproject.toml`, and that module
is imported the first time any registry is queried.

```toml
[project.entry-points."sensor_sim.plugins"]
my_extension = "my_package.sensor_sim_plugin"
```

## A policy

Follow LeRobot's layout in `src/sensor_sim/policies/<name>/`:

- `configuration_<name>.py`: a frozen dataclass of hyperparameters.
- `modeling_<name>.py`: a `Policy` subclass (`policies/base.py`) implementing
  `forward(batch) -> (loss, info)`, `predict_action_chunk(batch)` (actions in
  robot units), `stats()`, and optionally `reset()`. Keep normalization inside
  the policy; it receives and returns raw actions.
- Measurements → batch: subclass `policies/encoders/policy.py` `SensorPolicy`
  to reuse the per-modality stems (`encoders/modules.py`), the frame dataset
  and the normalizer (`encoders/data.py`), as ACT and Diffusion do. Otherwise
  implement `observation_batch`, `episode_dataset`, `training_samples` and `gather`.
- `__init__.py`: `POLICIES.register("<name>")(PolicyEntry(config=..., policy=...))`.

Select it with `--set policy.type=<name>`. Pass implementation-specific
hyperparameters through `policy.options`. Checkpoints are written with
`save_pretrained` and read with `policies.factory.load_policy`.

## A physics backend (another simulator)

Create `src/sensor_sim/sim/<name>/` with a class that implements
`PhysicsBackend` and a builder `build(scene, room, robot)` that reads the
scene bundle (`scenes.bundle.bundle_meshes`) and the placement record. Register:

```python
SIMS.register("<name>")(BackendEntry(build=build, needs_isaac=False))
```

Use `get_state()` to capture a detached snapshot and `set_state(snapshot)` to
restore it on the same initialized backend without stepping physics. The
Isaac snapshot restores public body and joint state, targets, and controller
history. PhysX solver caches are outside the snapshot. Call `close()` to
release simulator resources. Repeated calls are safe. Isaac closes its physics
stage and leaves the process-wide Kit runtime to process shutdown.

Set `needs_isaac=True` only if the backend must run in Isaac Sim's interpreter.
`sim/fake.py` is the smallest complete example.

## A sensor simulator

Write a builder that returns a `SensorSession` (`sensors/stream.py`) whose
`render(packet, camera, spp, offset)` returns the films named in
`sensors.measurements.grab_jobs`, and register it:

```python
SENSOR_BACKENDS.register("<name>")(build_session)
```

`sensors/mitsuba/wrist.py` is the reference. Select a backend via
`sensors.renderer`.

For an additional sensor, register a constructor in `SENSORS`. The sensor
implements `measure(packet, *, version)` and returns a NumPy array. Enable it
with `--set sensors.extra=[<name>]`. A policy processor reads it from
`measurements["policy"]["extra"]` live and from
`<version>_extra_<name>` in a collected observations archive.

## A scene source (another asset or scene generator)

Subclass `SceneSource` (`scenes/base.py`), implement `export(scene)` so it writes
`data/scenes/<room>/bundle/` with `scenes.bundle.write_bundle`, and register it in
`SCENE_SOURCES`. The room also needs a `placement.json` (robot base, object start
pose, goal pose and arm joints; see `scenes/placement.py`).
Set `scene_source` to its registered name before running `scenes export`.

## A robot

Add `src/sensor_sim/robots/<name>/` with its description under `data/robots/`,
and register a `RobotSpec` in `ROBOTS`. The current backends model the Panda's
kinematics and contact directly (`robots/franka/`), so a new arm needs a backend that supports it. The factory passes the selected
robot spec to that backend.

## A task

Subclass `Task` (`tasks/base.py`) with `success(pose)` and
`expert_action(packet)`, and register it in `TASKS`. Collected episodes are
labelled by the expert; evaluation scores the policy with `success` and
`position_error_m`.
