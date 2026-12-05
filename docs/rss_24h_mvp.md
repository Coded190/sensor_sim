# RSS 24-hour MVP

This file decides what runs inside 24 hours on the machine that is free now, and how those times are defined. The locked card stays in [rss_experiment_plan.md](rss_experiment_plan.md): task `place_t`, the three rooms, the Franka, the 5 mm and 15 degree tolerances, 32 samples per pixel, 512×512, and the train and eval counts. This file does not change that card. A policy run still starts from the experiment plan. The essential path is the one in [rss_mvp_plan.md](rss_mvp_plan.md). Livingroom and bathroom are not in this window. ACT is the only policy. The NAS is not used.

## Entry point

There is no single RSS driver yet. `train_all` in `src/sensor_sim/policy/train.py` still trains the old demo index and the modalities `normals`, `gt_normals`, and `dolp`. The 24-hour run needs a thin driver that checks the card, then calls the existing pieces in this order:

1. `scripts/policy/time_graph_replay.py` and `scripts/qualification/time_policy_arrival.py` write the per-room replay median.
2. `sensor_sim.policy.mitsuba_step.render_wrist` renders the loaded scene. One scene stays loaded for its 60 episodes.
3. `sensor_sim.policy.observe.downsample` reduces 512 to 128. The driver writes the float16 training copy under `reports/rss_place_t/`, stages it to `/dev/shm` before training, and deletes that room's 512 float32 frames after the copy is written. Kitchen1 frames 2 through 8 stay for the quality pair.
4. `PolicyNet.forward` in `src/sensor_sim/policy/nets.py`. `s0_rgb` sets `use_second=False`. `stokes` passes the 3-channel map (each of S1, S2, and S3 divided by S0, clipped to `[-1, 1]`, shifted into `[0, 1]`).
5. `_run_epochs` in `train.py` for 12,500 steps. The loss is the mean absolute error on the action chunk. The driver passes `place_t` rows and refuses the plateau return for a run that should count.
6. Eval rolls 100 control steps, re-renders, and scores the predicate in `src/sensor_sim/policy/tasks.py`.

Fail-fast order inside the same 24 hours: fill the gates, calibrate, remeasure kitchen1 on the GPU the waiter selects, run the quality pair and the interactive episode, render and train kitchen1 (6 runs), score one non-counting eval episode, then diningroom and ultramodern. Group evals by room so each scene loads once.

## What the 24-hour window contains

ACT only. Task `place_t`. Three rooms: kitchen1, diningroom, and ultramodern. Seeds 0, 1, and 2. Conditions `s0_rgb` and `stokes` come from one Mitsuba render. SmolVLA is not in this window.

Also inside the window, and not counted as finished pairs:

- Two Stokes replay timings, one each for diningroom and ultramodern, plus a kitchen1 remeasure.
- One kitchen1 quality pair. Coarse polarization against Mitsuba Stokes, frames 2 through 8. The score is the mean absolute error on the channels both methods write, over pixels with `S0 > 1e-4`.
- One kitchen1 interactive episode, 100 control steps.
- One 50-step train calibration.

## Machine the times assume

Surveyed on this host before the schedule was written.

| Resource | What the schedule uses |
| --- | --- |
| GPU 1 | NVIDIA RTX PRO 6000 Blackwell Max-Q, 97887 MiB, about 89 GiB free at the survey. |
| GPU 0 | Occupied by a vLLM EngineCore plus a small Python process, about 56 GiB used at the survey. |
| Host | 48 cores, about 137 GiB RAM available. `/dev/shm` is 126 GB and holds the training tensors. |
| Local disk | 297 GB free on a 7.3 TB volume that is 96% full. Code, checkpoints, the 128×128 training set, and the short-lived 512 frames. |

The schedule does not reserve a GPU. Before Mitsuba or PyTorch starts, the waiter polls `nvidia-smi` every 15 s and reads `memory.free` and `memory.used` on every GPU. It starts when some GPU has `free_mib >= need_mib`, and it picks the one with the most free memory. Another process may keep running. The kitchen1 still uses `need_mib=24576` (24 GiB) until a load records its peak. The next wait uses that peak plus 2 GiB. The log line is `event=gpu_wait gpu=... free_mib=... used_mib=... need_mib=... status=waiting|ready`. `CUDA_VISIBLE_DEVICES` is set to the chosen index.

The 0.390 s Stokes replay median was measured for kitchen1 on the machine the card calls 16 GB. The cited file `reports/policy/policy_arrival/spp32/kitchen1/timing.json` is not in the tree. The budget keeps 0.390 s until the selected GPU writes a new median. A new median replaces the stand-in for that room before its dataset render. It does not change spp, resolution, or the step formula.

## Time definitions

`arrival_s` is `median_policy_arrival_seconds` for Mitsuba Stokes with CUDA graph replay. The median uses frames 2 through 8. Frame 1 is warmup and is excluded. The clock starts at the measurement and stops when that measurement, the room image, and the joint state are in one observation. The policy forward is outside this clock. Samples per pixel are 32. The budget value is 0.390 s.

| Quantity | Formula | At 0.390 s |
| --- | --- | --- |
| Dataset, one room | `60 × 100 × arrival_s` | 2,340 s (39.0 min) |
| Dataset, three rooms | `3 × 2,340` | 7,020 s (1.95 h) |
| Eval re-render | `18 × 20 × 100 × arrival_s` | 14,040 s (3.90 h) |
| Interactive episode | `100 × arrival_s` after warmup | 39 s |

The 60 episodes are 50 train and 10 validation. One render stores the arrays for both conditions. Eval re-renders because the arm moves. The interactive episode is not an eval.

Scene load is outside `arrival_s`, because the median drops frame 1. The schedule holds 0.1 h per room, so three rooms are 0.3 h. A room whose load exceeds 15 min is logged and spends the slack below.

The 512 frames are written on the local disk and deleted after that room's 128 training copy exists, except kitchen1 frames 2 through 8. There is no NAS persist tail.

Train steps come from `src/sensor_sim/policy/train.py`, with the card's substitution of 100 frames for the literal 40:

`steps_per_epoch = max(8, 50 × 100 // 8) = 625`

`MAX_RGB_EPOCHS` is 20, so each ACT run is 12,500 optimizer steps. Batch size is 8. The image the net sees is 128×128 (`POLICY_IMAGE` in `src/sensor_sim/policy/observe.py`). The render stays 512×512. The plateau stop in `_run_epochs` (from epoch 5 on, the latest loss above 99% of the minimum of the previous two epochs) does not count as a finished pair, so the budget is the full 12,500 steps.

Train wall clock is not measured. Two rates are used until the calibration log exists.

| Rate | Step time | One run (12,500 steps) | Eighteen runs |
| --- | --- | --- | --- |
| Planning | 20 ms | 250 s (4.167 min) | 4,500 s = 1.25 h |
| Ceiling, the go/no-go bound | 100 ms | 1,250 s (20.83 min) | 22,500 s = 6.25 h |

The planning rate is a ResNet-18 at 128×128, batch 8, two encoders on the Stokes condition. It is an assumption, not a log. The eighteen-run column is `18 × 12,500 × step_seconds / 3600`.

The calibration is 50 steps of one ACT batch on the GPU the waiter selects. The log line is `event=train_calibration steps=50 step_seconds=<mean>`. Then `train_hours = 18 × 12500 × step_seconds / 3600` replaces both rates before the other trains start. A finished run later logs `event=train policy=act scene=... condition=... seed=... task_id=place_t train_seconds=... steps=12500`. No training GPU-hour is reported as measured until that line exists.

## 24-hour sum

Sequential on the selected GPU. Render and train do not overlap.

| Block | Hours | In which total |
| --- | --- | --- |
| Prep: two replay timings, kitchen1 remeasure, quality pair, interactive episode, 50-step calibration | 1.0 | both |
| Dataset render | 1.95 | both |
| ACT train at 20 ms/step | 1.25 | planning |
| ACT train at 100 ms/step | 6.25 | ceiling |
| ACT eval render | 3.90 | both |
| Scene-load allowance | 0.3 | both |

The 1.0 h prep allowance was not itemized per room. It now covers two replay timings instead of four, plus the kitchen1 remeasure. Planning total: `1.0 + 1.95 + 1.25 + 3.90 + 0.3 = 8.40 h`. Ceiling total: `1.0 + 1.95 + 6.25 + 3.90 + 0.3 = 13.40 h`. Slack at that ceiling: `24 - 13.40 = 10.60 h`.

## Minimum runs

The headline is the unweighted mean of the three scene scores. A scene score is the mean, over seeds 0, 1, and 2, of the paired difference. A paired difference is the `stokes` success rate minus the `s0_rgb` success rate. The success rate is the fraction of 20 eval episodes that pass the predicate. One episode is one binary trial. A scene with no finished pair is left out of the mean and listed as missing. It is not entered as zero.

The predicate, from the card and `src/sensor_sim/policy/tasks.py`, is all three true at the last of 100 control steps:

- The T center is within `POSITION_TOLERANCE_M` of the goal. That constant is 0.005 m. Position error is `||position - goal||` in meters, in 3D.
- The absolute wrapped yaw error is within `YAW_TOLERANCE_RAD`. That constant is 15 degrees.
- The gripper is open.

The smallest set that still produces that headline:

| Piece | Count | Finished pair |
| --- | --- | --- |
| Replay timings | 2, plus the kitchen1 remeasure | no |
| Quality comparison | 1 | no |
| Interactive episode | 1 | no |
| Train calibration | 1, 50 steps | no |
| Dataset renders | 3 | no |
| ACT trains | 18 = 3 rooms × 3 seeds × 2 conditions | yes, when the manifest matches the card and `steps=12500` |
| ACT evals | 18 × 20 episodes | yes |

Nine finished pairs (18 trains) is the minimum. Fewer seeds or fewer rooms change the headline.

Overflow rule, applied after the step calibration. If `1.0 + 1.95 + train_hours + 3.90 + 0.3` exceeds 24, drop seed 2 and no other factor. That leaves 12 trains and an eval render of `12/18 × 3.90 h = 2.60 h`. The dataset stays three rooms, because every seed reads the same frames. The written scene score is then the mean of seeds 0 and 1, and the report says the three-seed headline was not met. A room is not dropped before a seed.

## Storage

Render resolution stays 512×512, spp 32, variant `cuda_ad_spectral_polarized`. Two copies are written. They are different sizes because they serve different readers.

Training copy, on local disk and staged into `/dev/shm` before the first optimizer step. `downsample` to 128, float16: wrist S0 RGB, the 3-channel S1/S2/S3 map, and room RGB. `3 × 128 × 128 × 3 × 2 = 294,912` bytes per frame. Across 18,000 frames (3 × 60 × 100) that is `18,000 × 294,912 = 5,308,416,000` bytes, 5.31 GB when divided by 10^9 and rounded to two decimals. `step_seconds` is measured from this copy.

Full-resolution frames stay local and are not kept for the whole experiment. Each saved frame is the RGB copies of S0, S1, S2, and S3 plus room RGB, float32, 512×512. Spectral averaging (the arithmetic mean of the R, G, and B copies in [kitchen_policy.md](kitchen_policy.md)) happens when the fusion map is built, so a saved frame still has the three copies. Bytes per frame: `4 × 512 × 512 × 3 × 4 + 512 × 512 × 3 × 4 = 15,728,640`, which is 15.0 MiB. One room is 6,000 × 15,728,640 = 94,371,840,000 bytes, 94.37 GB when divided by 10^9. Three rooms kept at once would be 283.12 GB. Local free space is 297 GB on a volume that is already 96% full, so each room's 512 frames are deleted after its 128 copy is written. Kitchen1 frames 2 through 8 are the exception: 7 × 15,728,640 = 110,100,480 bytes. The quality pair reads those frames.

Eval frames are scored and discarded. Checkpoints and the `train_seconds` logs stay under `reports/rss_place_t/`.

## Gates before any eval

These rows are `unset` in the experiment card. The clock for the 18 evals does not start until they are filled. This file does not invent the numbers. The measurement rule is in the experiment plan.

- Goal position (m) and goal yaw (rad) for kitchen1, diningroom, and ultramodern.
- Wrist-camera translation (m) and pitch. One offset, parented to `panda_hand`, shared by every room. Translation is `(0, 0, fingertip_z - 0.05)` after the finger mesh is measured. Pitch is locked by the kitchen1 still.
