# RSS MVP plan

This file decides what is in the first submission. The locked card stays in [rss_experiment_plan.md](rss_experiment_plan.md): task `place_t`, the five rooms, the Franka, the 5 mm and 15 degree tolerances, 32 samples per pixel, 512×512, and the train and eval counts. This file does not change that card. A policy run still starts from the experiment plan.

## Deliverables

Five pieces. The first four are essential. The fifth is optional.

### 1. Sensor runtime

Essential. The result is a runtime table, not a success rate.

`median_policy_arrival_seconds` is the median over frames 2 through 8. Frame 1 is warmup and is excluded. The clock starts at the measurement and stops when that measurement, the room image, and the joint state are in one observation. The policy forward is outside the clock. Samples per pixel are 32. The source for `kitchen1` is `reports/policy/policy_arrival/spp32/kitchen1/timing.json`. That file does not record resolution. The experiment card locks 512×512 for later renders.

| Sensor | Median arrival (s) |
| --- | --- |
| RGB | 0.204 |
| Stereo | 0.428 |
| Depth | 0.201 |
| Normals | 0.221 |
| Flow | 0.222 |
| Segmentation | 0.190 |
| Materials | 0.220 |
| Points | 0.201 |
| Diffuse | 0.231 |
| Specular | 0.241 |
| Transmission | 0.231 |
| Emission | 0.221 |
| Thermal | 0.920 |
| Coarse polarization | 0.270 |
| SPAD | 0.215 |
| Events | 0.450 |
| Temporal RGB | 0.447 |
| IMU | 0.00097 |
| iToF | 0.489 |
| Mitsuba Stokes, original | 0.441 |
| Mitsuba Stokes, CUDA graph replay | 0.390 |

The experiment card uses the replay value, 0.390 s. Values above are those medians rounded to the millisecond, except IMU, which is 0.00097 s.

`diningroom`, `ultramodern`, `livingroom`, and `bathroom` have no Stokes replay median. Each needs one short replay timing before its dataset render. That timing is essential. It is not a training run. Until it exists, the experiment plan labels those rooms `kitchen1_stand_in` at 0.390 s.

### 2. Quality of approximations

Essential, and small. On `kitchen1` only, compare coarse polarization with Mitsuba Stokes on the same frames. Coarse polarization arrives in 0.270 s. Stokes replay arrives in 0.390 s.

The score is image error, not task success. It is the mean absolute difference between the coarse output and the Mitsuba Stokes output, on the channels both methods write, over pixels with `S0 > 1e-4`, frames 2 through 8. The result file lists those channel names. Other sensors are not in this pair.

### 3. Interactive loop

Essential. One episode of `place_t` on `kitchen1`. The Franka moves for 100 control steps. Stokes graph replay stays on one loaded scene. The check is that a changing pose still renders.

At the measured replay median, 100 steps cost 100 × 0.390 s = 39 s after warmup. Frame 1 is extra. This episode is not the 30-checkpoint eval.

### 4. Policy comparison

Essential. This piece is the experiment card. One task, `place_t`. Five rooms. Conditions `s0_rgb` and `stokes` come from one Mitsuba render.

ACT is the essential policy. Thirty trains: 5 rooms × 3 seeds × 2 conditions. Thirty evals, 20 episodes each.

Dataset render, using 0.390 s for every room until a room has its own median:

`dataset_render_s = 60 × 100 × 0.390 = 2,340 s` (39.0 min) per room.

Five rooms: `5 × 2,340 = 11,700 s` (3.25 h). One render stores S0 through S3, so the two conditions do not render twice. This extends the per-frame median. It is not a timed dataset render.

Eval re-renders, because the arm moves:

`eval_render_s = 30 × 20 × 100 × 0.390 = 23,400 s` (6.50 h).

The policy forward is outside both clocks.

Training wall clock is not in the repo. Each run logs `event=train policy=... scene=... condition=... seed=... task_id=place_t train_seconds=...`. No training GPU-hour is claimed until that log exists.

ACT steps are defined so the log can be checked. The budget substitutes the 100-frame episode into the trainer formula `max(8, n_episodes × frames // 8)`: `max(8, 50 × 100 // 8) = 625` steps per epoch. Twenty epochs are 12,500 steps per ACT run. Both conditions use that budget. The current trainer can stop early on a plateau. That stop is not part of the card. A run that stops early records the stop and does not count as a finished pair. The formula and the plateau rule are in the experiment plan.

SmolVLA repeats the same 30 trains and 30 evals. It is optional for the first figure. It runs only where free VRAM is at least 20 GiB, with `optimizer_steps=2000`. The published decay is 30,000 steps. This 16 GB machine does not load it. Its eval render is another 6.50 h, plus its own forward.

The headline stays the one in the experiment plan: for one policy, the unweighted mean of the five per-room paired differences. A paired difference is the `stokes` success rate minus the `s0_rgb` success rate, same seed. Policies are not pooled.

### 5. Broader sensors and tasks

Optional. A second task, or a policy input of stereo, thermal, events, or iToF, multiplies the 30 ACT runs. Those runs are not required for the first submission.

## Scenes and tasks

| Choice | Count | Role |
| --- | --- | --- |
| Task | 1, `place_t` | Essential. The prompt, the T, and the tolerances do not change. |
| Rooms in the policy figure | 5 | Essential for that figure. |
| Rooms in the runtime table | 1 measured (`kitchen1`), 4 still needing a Stokes replay median | The replay timings are essential. |
| Interactive episode | 1, `kitchen1` | Essential. |
| Quality pair | 1, `kitchen1` | Essential. |
| Extra tasks or sensors in a policy | 0 | Optional. |

## Runs

| Piece | Runs | Where |
| --- | --- | --- |
| Kitchen1 runtime table | Already measured | This machine |
| Stokes replay timing | 4 rooms, one short timing each | This machine, before that room's dataset |
| Quality pair | 1 comparison on `kitchen1` | This machine |
| Interactive episode | 1 episode | This machine |
| ACT trains | 30 | This 16 GB machine |
| ACT evals | 30 checkpoints × 20 episodes | This machine, 6.50 h of re-render at 0.390 s |
| SmolVLA trains and evals | 30 + 30 | Optional. Larger GPU, another 6.50 h of re-render |

Thirty ACT trains are the minimum that still covers every room and both sensor conditions. Sixty trains is the two-policy experiment.

## Resources

The essential path fits the 16 GB machine. The kitchen1 runtime table is already measured. What remains is four short replay timings, one quality pair, one interactive episode, the 3.25 h dataset, the 6.50 h ACT eval, and 30 ACT trains whose wall clock is logged and not yet known.

The optional path needs a GPU with at least 20 GiB free and another 6.50 h of eval render.

Goal poses for the five rooms, and the Franka wrist-camera offset, are `unset` in the experiment card. Policy eval does not start until those rows are filled.
