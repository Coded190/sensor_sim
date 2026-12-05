# RSS experiment plan

This file is the reference for the pick-and-place sensor comparison. A train or eval run starts here. It checks the card, then reads one scene's saved Mitsuba frames through that policy's own fusion module.

The task id on every run is `place_t`. The room changes. The task does not.

## Task

`place_t` places one object, the T, on one mark.

- Prompt, identical in every room: `Place the T on the mark.`
- Object: the same T mesh in every room.
- Start: drawn from the ±4 cm box around that room's goal. The box is the one recorded in `src/sensor_sim/policy/collect.py`.
- Goal: one pose per room, position and yaw in that room's frame. The pose is the only placement that changes with the room.

| Room | Goal position (m) | Goal yaw (rad) | status |
| --- | --- | --- | --- |
| kitchen1 | | | unset |
| diningroom | | | unset |
| ultramodern | | | unset |

Eval does not start while any goal row is `unset`. The three values are measured from that room's blend before they are written. The floor is the largest upward face cluster at the lowest height. The support is the largest upward face cluster 0.65 m to 1.20 m above the floor with area at least 0.05 m². The mark lies on that support, inset 5 cm from its boundary. The Franka base stands on the floor, outside the support, with the mark inside 0.80 m of `panda_link0`. A damped least-squares solve must put `panda_hand` 10 cm above the mark with hand +Z down. Goal yaw is the horizontal direction from the base to the mark, in radians in the room frame. A room that does not converge is `reason=unreachable` and stays `unset`. Livingroom and bathroom are not rooms in this experiment.

### Predicate

Success is one binary trial, the definition already used in `src/sensor_sim/policy/tasks.py`.

An episode succeeds when all three are true at the last control step:

- The T center is within `POSITION_TOLERANCE_M` of the goal. That constant is 0.005 m (5 mm). Position error is `||position - goal||` in meters, in 3D.
- The absolute wrapped yaw error is within `YAW_TOLERANCE_RAD`. That constant is 15 degrees. Yaw error is the absolute wrapped angle in radians.
- The gripper is open.

The slot predicate in `tasks.py` also requires the object to be attached. `place_t` requires the gripper to be open, because the object has been released on the mark. That release check is the same in every room and every sensor condition.

## Scenes

Three rooms. Stokes graph replay has been measured for `kitchen1` only. A room without a measured replay median does not enter the dataset render until that median is written in the table below.

| Room | What it is | Blend |
| --- | --- | --- |
| kitchen1 | Cabinets, counters, and appliances | `reports/multimodal_frames/kitchen1/props/scene.blend` |
| diningroom | A dining table and chairs | `reports/multimodal_frames/diningroom/props/scene.blend` |
| ultramodern | A modern open interior | `reports/multimodal_frames/ultramodern/props/scene.blend` |

Livingroom and bathroom were removed so the experiment is these three rooms. `kitchen_full_33` is another kitchen and is not a room in this experiment. `visionsim_kitchen1` is `kitchen1` under the visionsim asset name and is not a second room. `cube` is a test blend. Bedroom is omitted because the full Bedroom Mitsuba package hit a CUDA out-of-memory error on a 16 GB GPU.

## Franka

The arm is a Franka Panda. State is 8 numbers: 7 arm joints plus one gripper width. The action is 5 numbers, the definition in `src/sensor_sim/policy/arm.py`: a delta in x, y, z, and yaw, plus the absolute gripper width. `PolicyNet` already maps an 8-D state and a 5-D action.

`arm.py` scales the link lengths to a reach of about 0.25 m so the arm fits the 0.6 m Cornell room. These three rooms use the published Panda URDF `panda_arm_hand.urdf` (Isaac Sim `franka_description`) and the same joint-axis order (Z, Y, Z, Y, Z, Y, Z). The scaled lengths stay in the gray-room model. Forward kinematics go through `link_transforms` with `panda_joint1` through `panda_joint7`. The SO-101 names in `CONTROLLED_JOINTS` are not this arm.

Control is 20 Hz. The physics step is 0.002 s (500 Hz), the timestep already set on that MuJoCo model. Episode duration is 5.0 s, so ACT receives 100 control steps. ACT's chunk of 8 is replaned until those 100 steps are filled. The SO-101 rates in `docs/kitchen_policy.md` (120 Hz physics, 30 Hz control, 6 joints) are not this card.

The wrist camera is parented to `panda_hand`. One offset is used in every room. Hand +Z points toward the fingers. The finger joints in the URDF sit at `z=0.0584`. The fingertip plane is the maximum Z of the finger mesh in the hand frame, measured from that mesh.

| Field | Value | status |
| --- | --- | --- |
| Parent | `panda_hand` | |
| Translation (m) | `(0, 0, fingertip_z - 0.05)` once `fingertip_z` is measured | unset |
| Rotation | pitch about hand +Y, locked by the kitchen1 still | unset |

The translation is 5 cm back from the fingertip plane toward the wrist. The camera looks along its local -Z, the same Mitsuba convention as `pose_snapshot.py`. The starting pitch aims at a point 5 cm past the fingertips and 8 cm below the finger line. One kitchen1 still checks the mark. If the mark falls outside the central 60% of the 512 film, the pitch changes in 5 degree steps and the centering value is locked for all three rooms. Eval does not start while this offset is `unset`.

This experiment does not train SmolVLA. The worker at `scripts/policy/smolvla_worker.py` is not on the card.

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

## ACT fusion

ACT is the only policy on this card.

Fusion lives in `src/sensor_sim/policy/nets.py`. `PolicyNet` adds a second image through `fuse`. Those weights start at zero, so the first forward matches the RGB net. For `stokes`, that second stream is this policy's 3-channel map of S1, S2, S3. Each channel is divided by S0, clipped to `[-1, 1]`, then shifted into `[0, 1]`. The stem of that stream is the only new weights. `s0_rgb` sets `use_second=False`.

The loss is the mean absolute error on the action chunk, the ACT loss in `src/sensor_sim/policy/train.py`.

Call chain:

1. Load the saved S0, S1, S2, S3, room RGB, and joints for one frame.
2. `s0_rgb` builds wrist RGB from S0. `stokes` also builds the 3-channel Stokes map.
3. `PolicyNet.forward` in `nets.py` consumes that pair.
4. The ACT loss is mean absolute error against the action chunk.

## Metrics

Scores are computed per scene. Episodes are not pooled across scenes before the rate.

**Success rate.** The fraction of the 20 eval episodes that meet the predicate. One episode is one binary trial.

**Paired difference.** For one scene and one seed: the `stokes` success rate minus the `s0_rgb` success rate. The scene score is the mean of seeds 0, 1, and 2. The headline is the unweighted mean of the three scene scores. Each room has one vote. A scene with no finished pair is left out of the mean and listed as missing. It is not entered as zero. Every pair has `task_id=place_t`.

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

`dataset_render_s = n_episodes × episode_steps × arrival_s`, with 60 episodes (50 train and 10 validation) and 100 steps. One render stores S0 through S3, so the two conditions do not render twice.

- One scene at 0.390 s: 60 × 100 × 0.390 = 2,340 s (39.0 min).
- Three scenes: 3 × 2,340 = 7,020 s (1.95 h).

This extends the measured per-frame median across every training frame. It is not a timed dataset render. Scene load is assumed to stay outside the steady-state median because the median already drops frame 1.

Eval re-renders, because the arm moves. `eval_render_s = n_checkpoints × 20 × 100 × arrival_s`.

ACT is 3 scenes × 3 seeds × 2 conditions = 18 checkpoints. At 0.390 s per frame: 18 × 20 × 100 × 0.390 = 14,040 s (3.90 h). The policy forward is outside this clock.

Training wall clock is not in the repo. Each run logs `event=train policy=... scene=... condition=... seed=... task_id=place_t train_seconds=...`. No GPU-hour figure is claimed for training until that log exists.

The step count is defined so the log can be checked. `src/sensor_sim/policy/train.py` sets `steps = max(8, len(rows) * 40 // 8)` per epoch, and `MAX_RGB_EPOCHS` is 20. The literal 40 is the frame count that function was written with. This experiment's episode is 100 frames, so the budget substitutes 100: `max(8, 50 × 100 // 8) = 625` steps per epoch. Twenty epochs are 12,500 steps per ACT run. Both conditions use that budget. The same function can return before 20 epochs when, from epoch 5 on, the latest loss is above 99% of the minimum of the previous two epochs. That early stop is not part of this card. A run that stops early records the stop in the manifest and does not count as a finished pair.

The 18 ACT runs and their renders are the scheduled work. A run waits until some GPU has enough free memory for that step, and it uses the GPU with the most free memory. Another process may keep the rest of that GPU. Frames stay on local disk under `reports/rss_place_t/`. The NAS is not used.

## Runs

Minimum figure, ACT only. One task, three rooms, both sensor conditions.

1. Three dataset renders, one per room, after that room has a Stokes replay median.
2. Eighteen ACT trains: 3 scenes × 3 seeds × 2 conditions. `task_id` is `place_t` on every train.
3. Eighteen ACT evals, 20 episodes each, the same task.

| policy | scenes | seeds | conditions | trains |
| --- | --- | --- | --- | --- |
| ACT | 3 | 0, 1, 2 | s0_rgb, stokes | 18 |

Eighteen ACT trains are the minimum that still covers every room and both sensor conditions. Nine finished pairs is that minimum. Dropping a room or a seed changes the headline.
