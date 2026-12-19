# Architecture

`sensor_sim` runs a robot policy in closed loop while rendering its wrist
sensors two ways: physically (path-traced polarization, stereo, iToF, events and
IMU) and with analytic approximations from renderer ground truth ("approximate",
called "fast" until 2026-12-18). The question it answers is how much
the physical sensors change what a policy can learn and how fast it can act.

## Components

Each box is a registry of named implementations. The experiment config picks one
of each by name (see `configs/experiments/`). `sensor-sim list` prints what is
registered.

```
 scene source ──► scene bundle ──┬──► physics backend ──► packet (state, poses) ──┐
 (scenes/sources)  (data/scenes) │    (sim/)                                       │
                                 │                                                  ▼
                                 └──► sensor backend ◄──────────────────── one snapshot
                                      (sensors/)      renders approximate + physical films
                                           │
                                           ▼
                               measurements ──► policy (policies/) ──► action chunk
                                                    ▲                       │
                         task (tasks/): expert ─────┘ (labels)              ▼
                         and success predicate ◄──────────── physics backend.step(action)
```

| Part | Interface | Registry | Built-in |
|---|---|---|---|
| Robot | `robots/base.py` `RobotSpec` | `ROBOTS` | `franka_panda` |
| Physics backend | `sim/base.py` `PhysicsBackend` | `SIMS` | `isaac` (PhysX), `fake` (kinematic) |
| Scene source | `scenes/base.py` `SceneSource` | `SCENE_SOURCES` | `blender_layout` |
| Sensor backend | `sensors/base.py` builder | `SENSOR_BACKENDS` | `mitsuba` |
| Task | `tasks/base.py` `Task` | `TASKS` | `place_t` |
| Policy | `policies/base.py` `Policy` | `POLICIES` | `act` |

Everything downstream of a scene source reads only the **scene bundle**
(`data/scenes/<room>/bundle/`: `room_scene_manifest.json` plus PLY geometry), so
a new source never touches backends or renderers.

## One control step

1. `PhysicsBackend.packet()` returns the state after the last action: joint state,
   hand pose history, object pose, and link poses for the renderer.
2. `SensorStream.submit(packet)` freezes the snapshot. The sensor backend renders
   each camera of that snapshot as a separate call (`grab_jobs`): the Stokes film,
   a plain RGB render of the centre view, a first-hit iToF render with 4 × 4
   samples per pixel,
   the stereo pair, and an intensity frame for events. The approximate stack renders the
   centre view once for RGB, polarization and iToF. Each render is made
   once; [sensors.md](sensors.md) lists which sensor reads which render.
   `stream.pump()` renders one camera per control step, so sensing runs
   concurrently with control.
3. `finalize_pair` turns the films into measurements for both stacks
   (`sensors/measurements.py`): physical (VisionSIM iToF taps, v2e events,
   BMI088 IMU, linear Stokes S0–S2) and approximate (the same renders with ideal, noise-free
   sensor models).
4. When the action queue is empty, the policy reads the newest complete snapshot
   (both stacks share its `snapshot_id` and wrist view) and predicts a chunk of
   8 actions; the queue plays them at 20 Hz.
5. `PhysicsBackend.step(action)` advances exactly 25 physics ticks (500 Hz, 50 ms).
   The action's translation is a target relative to the measured pinch point. The
   hand command moves toward it by at most 5 cm per step in free space and 1 cm
   per step near the T, so a long move takes several actions.

Real-time is measured, not assumed: `age_s` (snapshot age at use) against the
chunk budget and `replan_stall_s` (wait for an observation) against the policy
budget, both recorded per replan in the eval files.

## Data flow of an experiment

```
sensor-sim collect   episodes/<scene>/         expert actions + both sensor stacks per step
sensor-sim train     checkpoints/<scene>/...   one policy per (version, condition)
sensor-sim eval      eval/<scene>/...          closed-loop episodes, final distance to goal
sensor-sim report    report/                   results table, demo checks, latency, physical vs approximate, sensor gain
```

All four write into one run directory (`sensor_sim/runs.py`), which also holds
`run.json`: the git commit, the resolved config, library versions and one entry
per command.

## Processes

Isaac Sim runs in its own Python 3.11 interpreter. Commands that step the Isaac
backend re-execute themselves under it (`cli/launch.py`), with this package, its
data and VisionSIM on `PYTHONPATH`. Under Isaac, the PyPI Mitsuba wheel is used,
which lacks the patched computation-graph reuse; the project venv (Python 3.12)
uses the patched source build from `third_party/mitsuba3`.
