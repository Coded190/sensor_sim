# RSS experiment plan

This file is the reference for the pick-and-place sensor comparison. A train or eval run starts here. It checks the card, then reads one scene's saved Mitsuba frames through that policy's own fusion module.

The task id on every run is `place_t`. The room changes. The task does not.

## Task

`place_t` places one object, the T, on one mark.

- Prompt, identical in every room and every policy: `Place the T on the mark.`
- Object: the same T mesh in every room.
- Start: drawn from the ±4 cm box around that room's goal. The box is the one recorded in `src/sensor_sim/policy/collect.py`.
- Goal: one pose per room, position and yaw in that room's frame. The pose is the only placement that changes with the room.

| Room | Goal position (m) | Goal yaw (rad) | status |
| --- | --- | --- | --- |
| kitchen1 | | | unset |
| diningroom | | | unset |
| ultramodern | | | unset |
| livingroom | | | unset |
| bathroom | | | unset |

Eval does not start while any goal row is `unset`.

### Predicate

Success is one binary trial, the definition already used in `src/sensor_sim/policy/tasks.py`.

An episode succeeds when all three are true at the last control step:

- The T center is within `POSITION_TOLERANCE_M` of the goal. That constant is 0.005 m (5 mm). Position error is `||position - goal||` in meters, in 3D.
- The absolute wrapped yaw error is within `YAW_TOLERANCE_RAD`. That constant is 15 degrees. Yaw error is the absolute wrapped angle in radians.
- The gripper is open.

The slot predicate in `tasks.py` also requires the object to be attached. `place_t` requires the gripper to be open, because the object has been released on the mark. That release check is the same in every room and every sensor condition.

## Scenes

Five rooms. Stokes graph replay has been measured for `kitchen1` only. A room without a measured replay median does not enter the dataset render until that median is written in the table below.

| Room | What it is | Blend |
| --- | --- | --- |
| kitchen1 | Cabinets, counters, and appliances | `reports/multimodal_frames/kitchen1/props/scene.blend` |
| diningroom | A dining table and chairs | `reports/multimodal_frames/diningroom/props/scene.blend` |
| ultramodern | A modern open interior | `reports/multimodal_frames/ultramodern/props/scene.blend` |
| livingroom | LivingRoom 21, upholstered furniture, a different floor plan | `dataset/qualification/asset_realism/source_runs/LivingRoom_full_21_retry/scene.blend` |
| bathroom | Bathroom 63, tile, a basin, and glass | `dataset/qualification/asset_realism/source_runs/Bathroom_full_63/scene.blend` |

`kitchen_full_33` is another kitchen and is not a room in this experiment. `visionsim_kitchen1` is `kitchen1` under the visionsim asset name and is not a second room. `cube` is a test blend. Bedroom is omitted because the full Bedroom Mitsuba package hit a CUDA out-of-memory error on a 16 GB GPU.

## Franka

The arm is a Franka Panda. State is 8 numbers: 7 arm joints plus one gripper width. The action is 5 numbers, the definition in `src/sensor_sim/policy/arm.py`: a delta in x, y, z, and yaw, plus the absolute gripper width. `PolicyNet` already maps an 8-D state and a 5-D action.

`arm.py` scales the link lengths to a reach of about 0.25 m so the arm fits the 0.6 m Cornell room. These five rooms use published Panda link lengths and the same joint-axis order (Z, Y, Z, Y, Z, Y, Z). The scaled lengths stay in the gray-room model.

Control is 20 Hz. The physics step is 0.002 s (500 Hz), the timestep already set on that MuJoCo model. Episode duration is 5.0 s, so every policy receives 100 control steps. SmolVLA replans every 50 steps, which is two chunks in the episode. ACT's chunk of 8 is replaned until the same 100 steps are filled. The SO-101 rates in `docs/kitchen_policy.md` (120 Hz physics, 30 Hz control, 6 joints) are not this card.

The wrist camera is parented to the Franka hand. One offset is used in every room.

| Field | Value | status |
| --- | --- | --- |
| Parent | Franka hand | |
| Translation (m) | | unset |
| Rotation | | unset |

Eval does not start while this offset is `unset`.

SmolVLA's published checkpoint was trained on an SO-101. A SmolVLA run fine-tunes that checkpoint onto this 8-D state and 5-D action. The optimizer cap for SmolVLA is 2,000 steps. The LeRobot default decay is 30,000 steps. The manifest records `optimizer_steps=2000`.

## Locked card

A run aborts when a recorded field differs from this card. `scene` and `condition` are the fields that vary. `condition` varies only inside a pair that shares scene, policy, and seed. `task_id` does not vary.

| Field | Value |
| --- | --- |
| task_id | `place_t` |
| spp | 32 |
| resolution | 512×512 for the room camera and the wrist camera |
| mitsuba_variant | `cuda_ad_spectral_polarized` |
| denoise | OptiX on RGB and S0 only. S1, S2, and S3 stay raw |
| physics_hz | 500 |
| control_hz | 20 |
| episode_steps | 100 |
| seeds | 0, 1, 2 |
| train_episodes | 50 per scene |
| val_episodes | 10 per scene |
| eval_episodes | 20 per checkpoint |
| state_dim | 8 |
| action_dim | 5 |

Denoise follows the wrist rule in `docs/kitchen_policy.md`. The flag is not changed per policy or per room.

## Sensor conditions

Both conditions come from one Mitsuba render of each frame. The saved frame holds S0, S1, S2, and S3. Comparing a Cycles RGB frame with a Mitsuba Stokes frame would mix the renderer into the sensor result, so Cycles RGB is not a condition.

- `s0_rgb`: the policy may read room RGB, wrist RGB formed from S0, and the 8-D state.
- `stokes`: the same arrays, plus S1, S2, and S3 from that render.

DoLP and AoLP are not a third condition. They are derived from S1, S2, and S0. Channel formulas for the saved arrays are the ones in `docs/kitchen_policy.md`: spectral copies are averaged, and `S0 <= 1e-4` yields zeros. How a policy uses those arrays is that policy's fusion.

## Per-policy fusion

Each policy fuses inside its own module. The other policy does not import that module. Both policies read the same saved arrays.

### ACT

Fusion lives in `src/sensor_sim/policy/nets.py`. `PolicyNet` adds a second image through `fuse`. Those weights start at zero, so the first forward matches the RGB net. For `stokes`, that second stream is this policy's 3-channel map of S1, S2, S3. Each channel is divided by S0, clipped to `[-1, 1]`, then shifted into `[0, 1]`. The stem of that stream is the only new weights. `s0_rgb` sets `use_second=False`.

The loss is the mean absolute error on the action chunk, the ACT loss in `src/sensor_sim/policy/train.py`.

Call chain:

1. Load the saved S0, S1, S2, S3, room RGB, and joints for one frame.
2. `s0_rgb` builds wrist RGB from S0. `stokes` also builds the 3-channel Stokes map.
3. `PolicyNet.forward` in `nets.py` consumes that pair.
4. The ACT loss is mean absolute error against the action chunk.

### SmolVLA

Fusion lives in `scripts/policy/smolvla_worker.py`. Room RGB and wrist S0 RGB stay on the frozen SigLIP path. S1, S2, and S3 become extra prefix tokens from a linear projection that exists only in that worker. `train_expert_only` stays true. The projection is created after `set_requires_grad`, so the expert-only freeze does not turn it off. This 16 GB machine does not load those weights. A SmolVLA run requires at least 20 GiB free and `optimizer_steps=2000`.

Call chain:

1. The same saved arrays as ACT.
2. `smolvla_worker.py` sends room RGB and S0 RGB through SigLIP.
3. The worker's own projection turns S1, S2, S3 into prefix tokens.
4. The loss is LeRobot's flow-matching loss on the action chunk.

A later policy adds a section and its own module. It uses this card and these saved arrays.

## Metrics

Scores are computed per policy and per scene. Policies are not pooled. Episodes are not pooled across scenes before the rate. A higher ACT score than a SmolVLA score is not a sensor result, because the fusion modules differ.

**Success rate.** The fraction of the 20 eval episodes that meet the predicate. One episode is one binary trial.

**Paired difference.** For one policy, one scene, and one seed: the `stokes` success rate minus the `s0_rgb` success rate. The scene score is the mean of seeds 0, 1, and 2. The policy headline is the unweighted mean of the five scene scores. Each room has one vote. A scene with no finished pair is left out of the mean and listed as missing. It is not entered as zero. Every pair has `task_id=place_t`.

**Final position error.** The median, over the 20 eval episodes, of the last-step position error in meters.

**Final yaw error.** The median absolute wrapped yaw error in radians, over the same episodes.

**Manifest check.** A run counts only when the recorded `task_id`, `spp`, `resolution`, `scene`, `episode_steps`, `control_hz`, `state_dim`, and `seed` equal the card. This is a gate, not a score.

## Compute

`arrival_s` is `median_policy_arrival_seconds` for Mitsuba Stokes with CUDA graph replay. The median uses frames 2 through 8. Frame 1 is warmup and is excluded. Samples per pixel are 32. The policy forward is outside this clock.

| Room | arrival_s | Source |
| --- | --- | --- |
| kitchen1 | 0.390 s | `reports/policy/policy_arrival/spp32/kitchen1/timing.json`, Stokes replay |
| diningroom | 0.390 s | `kitchen1_stand_in`, replace before that dataset render |
| ultramodern | 0.390 s | `kitchen1_stand_in`, replace before that dataset render |
| livingroom | 0.390 s | `kitchen1_stand_in`, replace before that dataset render |
| bathroom | 0.390 s | `kitchen1_stand_in`, replace before that dataset render |

`dataset_render_s = n_episodes × episode_steps × arrival_s`, with 60 episodes (50 train and 10 validation) and 100 steps. One render stores S0 through S3, so the two conditions do not render twice.

- One scene at 0.390 s: 60 × 100 × 0.390 = 2,340 s (39.0 min).
- Five scenes: 5 × 2,340 = 11,700 s (3.25 h).

This extends the measured per-frame median across every training frame. It is not a timed dataset render. Scene load is assumed to stay outside the steady-state median because the median already drops frame 1.

Eval re-renders, because the arm moves. `eval_render_s = n_checkpoints × 20 × 100 × arrival_s`.

ACT is 5 scenes × 3 seeds × 2 conditions = 30 checkpoints. At 0.390 s per frame: 30 × 20 × 100 × 0.390 = 23,400 s (6.50 h). SmolVLA repeats those 30 checkpoints on the other machine: another 6.50 h of render, plus the policy forward, which this clock excludes.

Training wall clock is not in the repo. Each run logs `event=train policy=... scene=... condition=... seed=... task_id=place_t train_seconds=...`. No GPU-hour figure is claimed for training until that log exists.

The step count is defined so the log can be checked. `src/sensor_sim/policy/train.py` sets `steps = max(8, len(rows) * 40 // 8)` per epoch, and `MAX_RGB_EPOCHS` is 20. The literal 40 is the frame count that function was written with. This experiment's episode is 100 frames, so the budget substitutes 100: `max(8, 50 × 100 // 8) = 625` steps per epoch. Twenty epochs are 12,500 steps per ACT run. Both conditions use that budget. The same function can return before 20 epochs when, from epoch 5 on, the latest loss is above 99% of the minimum of the previous two epochs. That early stop is not part of this card. A run that stops early records the stop in the manifest and does not count as a finished pair.

The 30 ACT runs and their renders are the work scheduled on this 16 GB machine. The 30 SmolVLA runs load only where free VRAM is at least 20 GiB.

## Runs

Minimum figure, ACT only. One task, five rooms, both sensor conditions.

1. Five dataset renders, one per room, after that room has a Stokes replay median.
2. Thirty ACT trains: 5 scenes × 3 seeds × 2 conditions. `task_id` is `place_t` on every train.
3. Thirty ACT evals, 20 episodes each, the same task.

| policy | scenes | seeds | conditions | trains |
| --- | --- | --- | --- | --- |
| ACT | 5 | 0, 1, 2 | s0_rgb, stokes | 30 |
| SmolVLA | 5 | 0, 1, 2 | s0_rgb, stokes | 30 |

Sixty trains is the two-policy experiment. The SmolVLA thirty repeat the ACT card on the larger GPU. The two policies are not pooled. Thirty ACT trains are the minimum that still covers every room and both sensor conditions.
