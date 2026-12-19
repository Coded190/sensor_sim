# Experiment: place_t sensor comparison

Config: [`configs/experiments/place-t-sensor-comparison.yaml`](../../configs/experiments/place-t-sensor-comparison.yaml).

## Question

- **RQ1.** Which added measurements improve task success over wrist RGB alone?
- **RQ2.** Which version of each sensor produces better task performance? Train
  and evaluate one ACT policy on the fast version and another on the physical
  version. Pair expert trajectories, evaluation starts and training seeds.
  Hold the scene, input condition and ACT recipe fixed. Match render samples
  per pixel to isolate the sensor model, and report success and goal coverage
  by sensor and training seed.

The cross-version checkpoint study measures transfer. The timing study measures
whether the sensor stack fits within the control loop's time budget.

## Kitchen1 camouflage controls

The original `camouflage` condition gives the matte T the counter's diffuse
color. It is the geometry and low-color-contrast control. For the polarization
pilot, replay the same T, wrist poses and matte counter with a second T that
uses the same diffuse color in the renderer's polarizing plastic material.
Compare local RGB contrast and degree of linear polarization (DoLP) inside
the visible T and in a nearby ring. Use the paired replay to check that the
polarization cue survives at task viewpoints before interpreting ACT scores.
The current simulator models polarization without sensor noise.

## Task

`place_t` (push-T): a Franka Panda pushes a T-shaped block (50 × 52 × 12 mm)
onto a goal outline on a support surface (a counter or table). The same T and
the same prompt are used in every room; only the room and its goal pose change.

An episode succeeds when, at its last control step, the T covers at least 80%
of the goal outline in the support plane (`tasks/place_t/task.py`). That allows
about 4.5 mm of position error or about 12° of yaw on its own. There is no
gripper condition. Each episode also records coverage, IoU, planar position
error and yaw error, which are informative even when no episode succeeds.
[../scene-setup.md](../scene-setup.md) describes how the T and goal are placed.

## Rooms

`kitchen1`, `diningroom`, `ultramodern` (`data/scenes/`). Each room's
`placement.json` holds the robot base, the T start pose, the goal pose and the
arm joints fitted to the hand-placed arm in the room's setup blend.

## Robot and control

- Franka Panda (`data/robots/franka_description`), state = 7 arm joints + finger.
- Action (5): target for the pinch point relative to its measured position (m), yaw increment (rad), gripper command.
- The hand command moves at most 5 cm per step (1 m/s) in free space and 1 cm per step (0.2 m/s) near the T.
- Physics 500 Hz, control 20 Hz (25 ticks per step), 100-step episodes at full scale.
- ACT predicts 8 actions per call and plays all 8 before replanning (2.5 Hz).
- Wrist camera on `panda_hand`, 512×512 film, 128×128 policy images.

## Sensors

Each control step is rendered once per camera from the same Isaac snapshot; both
stacks are derived from those renders and share the snapshot and wrist view.

| Sensor | Physical | Fast |
|---|---|---|
| polarization | Stokes S0–S3 from Mitsuba `cuda_ad_spectral_polarized` | Stokes from the surface normals and the Fresnel model |
| stereo | two rendered eyes, 1.8 cm baseline | two 1-spp eyes |
| iToF | VisionSIM correlation taps from depth and albedo | ideal depth and homodyne phase |
| events | VisionSIM v2e events from the intensity frame | thresholded frame difference |
| IMU | VisionSIM IMU emulation from the hand pose history | finite differences, quantized |

Physical renders use 32 samples per pixel (`sensors.spp`).

## Conditions

A condition is the subset of sensors the policy reads on top of wrist RGB and
the joint state (`SENSOR_CONDITIONS` in `sensors/measurements.py`):
`s0_rgb` (RGB only), `stokes`, `stereo`, `itof`, `events`, `imu`, `stereo_imu`,
`all`. Each image sensor has its own ResNet-18 stem in ACT and Diffusion
Policy (`policies/encoders/`), and the IMU has its own MLP. ACT reads every
stem's tokens in its transformer encoder; Diffusion Policy conditions its UNet
on each stem's spatial-softmax keypoints. Fast and physical versions of a
sensor share the input layout in `docs/sensors.md` (Policy inputs).

## Procedure

Training data are demonstrations by the scripted expert
(`tasks/place_t/expert.py`). At a standoff 5 cm behind the crossbar and 5 cm
above the T it lines up with the stem and turns the hand until the 33 mm
side of the closed fingertips lies along the crossbar, with the wrist camera
(which looks toward hand −X) facing along the push, then closes in behind the
crossbar's centre on the stem axis. No action moves more than 5 cm. Once in contact it pushes along the stem.
The T sticks to the flush fingertips, so the expert steers by turning the hand
toward a pure-pursuit yaw with a 3 cm lookahead onto the goal's stem line. It
backs off once the T covers 90 % of the goal outline. During the push the
wrist camera sees the T between the fingertips and the goal outline ahead.
Every step records both sensor stacks.

In kitchen1 with the start pose, jitter and shoves of
`configs/experiments/push-t-kitchen1-prelim.yaml`, 20 of 20 physics-only Isaac
episodes (`scripts/experiments/expert_probe.py --config`, seeds 0–19) reached
coverage 0.80. They completed in 76–102 control steps and ended at coverage
0.90–0.92, 1.7–2.1 mm and 0.0–1.1° from the goal. The authored start pose was
not re-measured over 20 episodes with this approach.

```bash
uv run sensor-sim collect                                   # all rooms
uv run sensor-sim train --condition s0_rgb --version physical
uv run sensor-sim train --condition stokes --version physical
# ... one train and one eval per (condition, version)
uv run sensor-sim eval  --condition stokes --version physical
uv run sensor-sim report
```

Full scale (the planned reference run): `--set collect.episodes=50 --set
collect.steps=100`, `train.steps=12500` (default), seeds 0, 1 and 2
(`--seed`), and `--set eval.episodes=20 --set eval.steps=100`.

## Outputs

`report/` in the run directory (see `eval/report.py`):

- `latency.json`: per-sensor time for each stack, and whether observations arrive
  within the 0.4 s chunk budget (`realtime_chunk`) and replanning stays under
  0.05 s (`realtime_replan`).
- `physical_vs_fast.json`: median final distance to goal for policies on the
  physical versus the fast stack, per condition, plus same-view measurement gaps.
- `sensor_gain.json`: error reduction of each condition over `s0_rgb` on the
  physical stack. Positive means the sensor helps.

No real robot is involved; these are simulated results.
