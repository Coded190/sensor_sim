# Experiment: kitchen1 push-T preliminary sensor study

Config: [`configs/experiments/push-t-kitchen1-prelim.yaml`](../../configs/experiments/push-t-kitchen1-prelim.yaml).
Driver: [`scripts/experiments/kitchen1_grid.sh`](../../scripts/experiments/kitchen1_grid.sh), which calls [`grid.py`](../../scripts/experiments/grid.py).

**Status (2026-12-14): the grid is finished; [results](#results) and [answers](#rq1-and-rq2) are below.** 314 jobs on two machines, none failed. All results from before 2026-12-13 (v3 and the two earlier grids) are superseded: their image encoders could collapse, the room was gray and the fast sensors used 1 spp. The sections below say what they taught.

## Why the first grid failed

The expert read the T pose from the simulator and flew over the T in the first 4 or so control steps. The wrist camera did not show the T until about step 30–50, when the hand was already lined up.

- **The policies ignored the T.** Where the hand came down, its position moved 0.00 mm (ACT, 7 cells) and 0.01 mm (Diffusion, 11 cells) per 1 mm of T start offset. The demos moved 0.96 mm.
- **9 of 16 ACT cells skipped the opening move,** on their own training demos too. Actions were the whole remaining distance (up to 0.68 m), and the large values filled about 4 of 155 steps.

Changes: the hand starts behind the T with the T and the goal in the wrist image (`task.start_view`), with ±2 cm and ±0.1 rad of hand jitter; expert translations are at most 5 cm per action; collect adds sideways shoves during the approach (`collect.disturb_m`), and the label stays the expert's action. The expert succeeded in 20 of 20 physics-only episodes with these settings. `scripts/experiments/follow_check.py <run>` measures whether the hand follows the T.

## Fixing the recipe on one cell

Physical `s0_rgb`, the same 10 eval start poses in every row, one training seed. Ten episodes separate 0 from 5 successes, but not 4 from 5 (the 95 % interval of 5 of 10 is 24–76 %).

| Policy | Demos | Training steps | Change | Successes | Median coverage | Median position error |
|---|---|---|---|---|---|---|
| ACT | 20 | 12 500 | new demos | 0 | 48 % | 10.6 mm |
| ACT | 20 | 12 500 | + warmup, cosine decay, clipping | 0 | 50 % | 9.7 mm |
| ACT | 50 | 12 500 | + 30 demos | 4 | 74 % | 5.7 mm |
| ACT | 50 | 31 250 | + longer training | 5 | 80 % | 3.8 mm |
| Diffusion | 20 | 12 500 | new demos | 0 | 34 % | 14.5 mm |
| Diffusion | 50 | 12 500 | + 30 demos | 0 | 47 % | 11.2 mm |
| Diffusion | 50 | 12 500 | + fresh noise at each replan | 2 | 27 % | 20.7 mm |
| Diffusion | 50 | 31 250 | + longer training | 5 | 79 % | 3.9 mm |

- **ACT's image stem collapsed** at a constant learning rate of 1e-4: its features stopped varying with the image, and swapping the image changed the action by 0.0 mm. With warmup, decay and clipping the swap changes it by 4.9 mm.
- **Diffusion repeated one noise sample** at every replan. With seed 0 that added 1.9 mrad of yaw per step on held-out demos, and the T ended 10–16° turned in 9 of 10 episodes.

### Ignored sensors (2026-12-13)

With several sensors, ACT often ignored one or more of them. An image encoder trained from scratch returned the same features for every image. The table gives how far the action moves, in mm, when one sensor's input is swapped for that of another demo. ACT, one training seed, old gray demos.

| Cell | Encoder | Steps | RGB | Polarization | Stereo | iToF | Held-out error |
|---|---|---|---|---|---|---|---|
| `stokes` fast | scratch, sensor dropout 0.3 | 10 000 | 0.05 | 1.82 | – | – | 4.40 |
| `stokes` fast | ImageNet | 10 000 | 2.59 | 2.59 | – | – | 3.21 |
| `stokes` physical | ImageNet | 10 000 | 2.99 | 2.67 | – | – | 2.87 |
| `all` fast | ImageNet | 10 000 | 0.23 | 1.61 | 2.48 | 0.60 | 2.54 |
| `all` physical | ImageNet | 10 000 | 0.80 | 1.37 | 3.01 | 0.12 | 2.74 |

- Sensor dropout alone did not help. Starting every encoder from ImageNet weights did (`pretrained_stems`).
- In `all`, a small response can also mean that another sensor carries the same information.

### Shorter training (2026-12-13)

Successes of 30, one training seed, old gray demos, ImageNet encoders, the same start poses in each row.

| Policy | Cell | Short | Long |
|---|---|---|---|
| ACT, 10 000 against 31 250 steps | `stokes` fast | 13 | 16 |
| | `stokes` physical | 19 | 17 |
| | `all` fast | 22 | 25 |
| | `all` physical | 21 | 23 |
| Diffusion, 7812 steps at batch 32 against 31 250 at batch 8 | `s0_rgb` physical | 22 | 20 |
| | `all` physical | 23 | 22 |
| SmolVLA, 7812 steps at batch 32 against 31 250 at batch 8 | `s0_rgb` physical | 22 | 18 |

- **ACT.** Pooled coverage differs by +0.1 ± 4.5 points (95 % interval over 120 start poses). The limit set before the test was a drop of 10 points. The grid uses 12 500 steps.
- **Diffusion.** Both recipes see the same number of images. Pooled coverage at batch 32 differs by −3.4 ± 8.2 points over 60 start poses: no clear difference, but a small loss is not ruled out. Held-out error in y for `s0_rgb`: 3.36 mm at batch 32, 3.25 mm at batch 8. Training took 11 and 32 min. For `all`: 2.95 and 3.00 mm, 18 and 42 min.
- **SmolVLA.** Coverage at batch 32 differs by +6.2 ± 7.8 points over 30 start poses. Held-out error in y: 3.46 and 3.31 mm. Training took 16 and 58 min. Only this one-camera cell was tested. The learning rate, 1e-4, is LeRobot's preset.
- **TF32 for convolutions** adds 27 % Diffusion steps per second at batch 8 (14.7 to 18.6). The Diffusion tests above also used it for matrix products. The grid does not: there it made attention fail with CUDA errors in `tests/test_run_logs.py`.
- The intervals cover the start poses, not another training seed.

### One training seed is noisy (2026-12-13)

Two machines ran the same config with the same seeds. Both demo sets had 50 of 50 successes, but their files differ, and so did the results (ACT, scratch encoders, successes of 30):

| Cell | RTX 5080 | RTX PRO 6000 |
|---|---|---|
| `imu` fast | 18 | 5 |
| `events` fast | 9 | 18 |
| `all` fast | 11 | 18 |
| `itof` fast | 4 | 11 |
| `stereo` fast | 13 | 8 |
| `s0_rgb` fast | 7 | 7 |
| `s0_rgb` physical | 6 | 13 |
| `itof` physical | 6 | 10 |

The differences imply a standard deviation of about 17 points between two runs of one cell. At that spread two cells must differ by about 48 points with one seed, or 28 with three, before the difference exceeds its 95 % interval. More eval episodes do not help, because most of the spread comes from the training.

### Faults found in the code audit (2026-12-12)

All of them were fixed before the grid. The recipe tests above used only RGB, so the two sensor faults did not affect them.

| Fault | Effect | Fix |
|---|---|---|
| The stereo eyes were offset along the image's vertical axis | The gripper blocked most of the right eye's view | Horizontal 18 mm baseline, 35 mm in front of the hand |
| iToF amplitude was divided by the frame's brightest pixel | 99 % of the scene was below 0.00075, so the channel was blank | Log amplitude with a fixed reference |
| Physical iToF had no noise | Its depth matched the ideal sensor to 0.1 mm, so fast and physical iToF tested almost nothing | Shot and read noise on the taps, with assumed values |
| SmolVLA trained at a constant learning rate | Its own preset warms up and decays to 2.5e-6, with AdamW betas (0.9, 0.95) | The trainer uses LeRobot's preset |
| SmolVLA's sampling noise had no seed | The same checkpoint and start poses gave different results in two runs | Diffusion and SmolVLA noise is seeded per episode |
| `collect_summary.json` was written before the demos | After a crash while saving, the grid would have counted the demos as complete | The summary is written last, and files replace the old ones only when complete |
| The grid reused any finished cell | New demos, another step count or another episode count kept old results | Those cells run again |
| A missing sensor ended an eval episode as a failure | A sensor fault would have counted against the policy | The eval stops with an error |

## Design

The main grid is 40 cells in kitchen1 with one training seed (0): ACT on 8 conditions × 2 sensor versions, Diffusion and SmolVLA on 6 × 2. Those two skip `imu` and `stereo_imu`: the policy already reads the arm's state, so we expect the IMU to add least. ACT tests it.

- **Policies.** ACT and Diffusion Policy are faithful ports with a ResNet-18 stem per sensor. Each stem starts from ImageNet weights with frozen BatchNorm (`pretrained_stems`) and learns at a tenth of the rate of the rest. SmolVLA gets one camera per image sensor. Its SigLIP encoder is frozen for every condition, because training it with six cameras needs more than 16 GB.
- **Conditions.** `s0_rgb`, `stokes`, `stereo`, `imu`, `itof`, `events`, `stereo_imu`, `all`.
- **Versions.** Physical: Mitsuba renders at 32 spp, VisionSIM iToF, events and IMU, and a camera noise model. Fast: the same renders (1 spp in every run before 2026-12-13) and idealized sensors. Both feed the same policy input layout.
- **Data.** 50 successful expert demos (seeds 0–49) and 6 held-out demos (seeds 500–505) that no policy trains on, each 125 control steps at 20 Hz. T start jitter is ±2 cm in xy and ±0.17 rad in yaw, seeded.
- **Training.** ACT: 12 500 steps at batch 8. Diffusion: 7812 steps at batch 32 and twice the learning rate. SmolVLA: 7812 steps at batch 32 and the same learning rate, with each image encoded once by the frozen SigLIP. [Shorter training](#shorter-training-2026-12-13) has the tests. All three policies warm up and then decay the learning rate. `metrics.json` holds a hash of the demos each checkpoint saw.
- **Eval.** 30 episodes per cell in synchronous mode. An eval renders only the sensors that the policy reads, and only on the steps that a plan reads: 1 in 8 for ACT and SmolVLA, 2 in 8 for Diffusion. Events and IMU are measured on every step, because each reading depends on the one before. On one recorded episode (41 steps, both versions) this gave the same policy inputs as rendering everything: events, iToF and IMU were identical or within 1e-7, and images differed by at most 0.011 radiance units, as two identical full runs do. In our three 31 250-step tests, coverage differences per start pose between two policies had a standard deviation of 0.46–0.61. That gives a 95 % half-width of about 33 points with 10 episodes, 19 with 30 and 15 with 50. Eval seeds are offset by 10 000 from collect seeds.
- **Success.** The T covers at least 80 % of the goal outline at the last step.
- **Rendering.** Every wrist camera renders a 256 × 256 film, box-averaged to the 128 × 128 policy input. The film was 512 until 2026-12-12; it was halved to save render time.
- **Scene.** The room has its Blender colors and see-through glass; every other room surface is matte (`docs/scene-setup.md`, Room colors). The T is half diffuse orange, half smooth copper. Each room has a calibrated area light (`docs/sensors.md`, Lighting). Grids before commit b6fea36 (2026-12-12) were rendered with wrong room normals: the ceiling was black, and physical polarization reached only the T's front face (`docs/sensors.md`, open issue 1). They were stopped, and their results must not be mixed with later ones.

## Studies that answer the research questions

The main grid alone cannot answer RQ1 and RQ2: it has one training seed, every sensor always present, one amount of data and one easy room. These studies add the rest. They are part of the two shares below.

| Study | Question | What runs | New trainings | New evals |
|---|---|---|---|---|
| `cross` | Supplementary transfer: how well do policies tolerate a switch in sensor version? | ACT checkpoints on the other sensor version, against the policy trained on that version | 0 | 16 |
| `drop` | RQ1: redundancy and sensor loss | ACT `all`, with and without modality dropout (0.3, RGB included), with each sensor missing in turn | 2 | 26 |
| `samples` | RQ1: sample efficiency | ACT on 10 and 20 demos for `s0_rgb`, `stereo`, `itof`, `all`; 50 demos come from the grid. Same number of steps | 16 | 16 |
| `seeds` | Is a gain larger than the training noise? | ACT, all 16 cells, training seeds 1 and 2 | 32 | 32 |
| `camouflage` | RQ1: which sensors survive an RGB failure? | The ACT checkpoints, with the T in the counter's matte colour at eval | 0 | 16 |
| `challenges` | RQ1: which sensors help when the policy can train in the hard condition? | ACT, all 16 cells, in two scenes: the T in the counter's colour, and dim light. Each has its own demos in `<run>/challenges/<name>/` | 32 | 32 |

- **Dim** is refused at eval only. Images are in radiance units, so a policy trained in the lit room would get inputs 200 times smaller. That tests the scaling, not the sensor.
- **Why ACT only.** It is the cheapest policy to train. A result from these studies is about ACT until it is repeated on another policy.
- **A gain counts as a finding** only if its sign is the same for every training seed. The interval over start poses alone is not enough.
- **Still missing:** transparent and reflective objects, occlusion, held-out objects and materials, sensor saturation and motion artifacts. The rooms now have real colors and see-through glass, but the T and the counter are opaque.

The design follows published work: [policies lose performance when a sensor disappears unless training drops sensors too](https://proceedings.mlr.press/v270/skand25a.html); [extra sensors can hurt when there is little data](https://arxiv.org/html/2603.28422); [simulated sensor noise decides whether a depth policy transfers](https://huggingface.co/papers/2509.02530).

## How to run

Every machine runs the same commit, config and demos. Each one runs its own share of the jobs, so no training or eval is repeated. A comparison never mixes machines: a policy, a study or a training seed stays in one share. `SHARES` in `grid.py` defines them, and `tests/test_grid.py` checks that they do not overlap.

| Order | `--share 1` | `--share 2` |
|---|---|---|
| 1 | Demos, then ACT: 16 cells | Diffusion: 12 cells |
| 2 | ACT studies: `cross`, `camouflage`, `drop`, `samples` | `challenges` (ACT): camouflage, then dim |
| 3 | SmolVLA: 12 cells | ACT training seed 2: 16 cells |
| 4 | ACT training seed 1: 16 cells | |
| **Trainings / evals** | **62 / 118** | **60 / 60** |

On a prepared machine (see [`docs/setup.md`](../setup.md), "New machine"):

```bash
uv run python scripts/setup/check_machine.py                 # every line ok
make smoke                                                   # 80 scripted steps under Isaac
scripts/experiments/kitchen1_grid.sh --share 1 --dry-run     # list the jobs
scripts/experiments/kitchen1_grid.sh --share 1               # first machine

# Second machine, after share 1 has its demos. RUN1 and RUN2 are the two run folders.
rsync -a "$RUN1"/episodes "$RUN1"/episodes_heldout "$RUN2"/
scripts/experiments/kitchen1_grid.sh --share 2 --run-dir "$RUN2" --same-as "$RUN1"/grid/fingerprint.json
```

Without options the script runs both shares on one machine.

- **What must match.** Each driver writes `grid/fingerprint.json`: hashes of the code, the config and the demos, the pretrained weights, and package versions. `--same-as` refuses to start if one of them differs. GPU, driver and host may differ. The driver also refuses uncommitted changes.
- **Where output goes.** The run lives in `$SENSOR_SIM_OUTPUT_DIR/push-t-kitchen1-prelim/grid/`. Rerun the same command to resume. Logs are in `grid/logs/<job>.log`. Status, wall time and peak memory per job are in `grid/state.json`.
- **GPU use.** The driver uses every visible GPU and fills up to 90 % of each card's memory (`--gpu-fraction`).
- **SmolVLA recipe.** The script freezes SigLIP on every machine, so a 16 GB and a 96 GB card run the same experiment. `--no-freeze-vision` trains SigLIP too. That needs more than 16 GB with six cameras, and its results must not be mixed with frozen ones.
- **Held-out demos.** A job collects 6 demos with seeds 500–505 into `episodes_heldout/`. No policy trains on them.
- **Two machines.** Each machine needs its own run folder. A lock (`grid/driver.lock`) stops two drivers from using one folder on shared storage.
- **Parallel jobs.** Set `SENSOR_SIM_GRID_CPU_SLOTS` and the two variables beside it in `.env` (`docs/setup.md`). They change the speed, never the results.
- **Moving a run.** Stop the driver, then copy the folder with `rsync -a`. The grid compares file times to find stale results, so a copy that changes the times would repeat finished jobs.
- **Report.** `report` writes `report/` at the end. Copy the finished run with `make publish-run RUN=<run dir>`.

### Final check: look at the data and the policies

Run this after both grids finish. Set RUN1 and RUN2 to the original run folders with demos and traces.

For `grid-one-seed` (layout 4), run the command from a separate checkout of `e6cdb46` with its own environment. The demo views use saved observations. For policy videos, `verify_run.py` recomputes non-RGB sensors with the code it imports and does not check the layout. Layout 5 would show corrected iToF and event images that the policies never saw.

Physical events draw fresh noise. Share 2's grid fingerprint matches `d8563c1`. The verification checkout at `e6cdb46` already includes the quiet-frame fix in `87d5f90`. Use the saved demo observations to inspect the original [dim-light event dropouts](../sensors.md#open-issues-not-changed).

```
uv run python scripts/experiments/verify_run.py --run fourier=$RUN1 --run rtx5080=$RUN2 --out outputs/verification
```

Open `outputs/verification/index.html`. It shows:

- **Sensors.** For each demo set: every image sensor, fast and physical, at four steps of one demo; the IMU curves; a video of one demo; and each input's range. Inputs with invalid values, or that are constant in more than 5 % of the steps, are listed at the top.
- **Settings.** Resolution and samples per pixel of every picture, and each policy's size and training recipe.
- **Policies.** For each eval: the first success and the first failure. Each video has a side view, the RGB image of the last plan, the paths from above, and every other sensor the policy read at that plan. The trace stores only RGB, so the other sensors are measured again from the recorded motion, with the run's settings and seeds. No policy runs again.
- **Contradictions.** Every episode's recorded motion is compared with its score. The RGB image is measured again too and compared with the recorded one.

**How exact the measured sensors are.** Measured on the first 40 steps of demo 0, against the stored demo: fast images are equal; physical RGB, stereo, polarization and iToF correlate at 0.999 or more; the IMU at 0.999, because joint angles between control steps are interpolated. Physical events show the same scene but draw new random noise.

**Expected warning:** physical polarization is constant in the `camouflage` demos. Only the T polarizes light in this room ([open issue 1](../sensors.md)), and the camouflaged T is matte. So physical `stokes` in `camouflage` is a policy without vision, not a test of polarization.

**Expected warnings in `dim`:** fast events are empty in 88 % of the steps, and physical events in 6 %. See open issues 10 and 11 in the [sensor notes](../sensors.md).

### Charts for a report

`push_t_figures.py` draws the result charts (PNG and SVG) and writes `results.csv`, one row per eval. RUN is a folder with the evals and traces of both machines. The check page must exist first.

```
uv run python scripts/experiments/push_t_figures.py --run $RUN --checks outputs/verification --out outputs/push-t-kitchen1-draft
```

## What a run records, and where to look

| Question | File |
|---|---|
| Are the demos sound? | `report/dataset.json`: start-pose range, motion per episode, action ranges, each sensor's range, constant or repeated frames, fast-to-physical difference |
| Did training work? | `checkpoints/.../final/train_log.jsonl`, plotted in `report/charts/kitchen1/training/` |
| Which model and settings? | `checkpoints/.../final/`: `model.json` (parameters per module), `architecture.txt` (every layer), `metrics.json` (optimizer, batch, seed, versions), `config.json`; git commit in `run.json` |
| What did the arm do? | `traces/.../seed0.npz`, every step; pictures in `report/charts/kitchen1/rollouts/` |
| How did each study do? | `report/results.md`, under "Studies"; every row is paired with its own reference |
| How did each cell do? | `report/results.md`, `.csv`, `.json`; one `event=grid_cell` line per cell in the driver's output while the grid runs |

- **Training log.** Every 100 steps: loss and its parts, gradient norm before clipping, share of clipped steps, learning rate, steps per second, GPU memory. Every 2500 steps (`train.probe_every`): action error on training and held-out demos, split into approach and push, with its signed mean; how far the action moves when one input comes from another demo; how much each image stem varies. The probe does not change the trained weights (`tests/test_run_logs.py`). SmolVLA swaps inputs only after the last step, because each swap costs a full pass.
- **Outcome labels.** `success`, `near_miss` (coverage 70–80 %), `never_touched`, `touched_not_pushed`, `lost_contact` (moved less than half the way), `rotated` (over 12°), `off_line`, `short`, `overshoot`. They are rules in `eval/trace.py`. Check them against the rollout pictures.
- **Flags.** `stem_collapsed`, `ignores:<input>`, `yaw_bias`, `overfit`, `still_improving`, `gradient_spike`, `loss_not_finite`, `often_not_pushed`. The thresholds are rules of thumb in `eval/results.py`. With many sensors, `ignores:<input>` can also mean that the other inputs carry the same information.
- **Comparisons** are paired by start pose, with bootstrap intervals. They do not cover the spread between training seeds.

These choices follow published advice: [log the gradient norm before clipping](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/faq); [report intervals, continuous metrics and failure modes, not only success](https://arxiv.org/html/2409.09491v1); [do not pick a policy by offline action error](https://huggingface.co/blog/m1b/validation-loss-robotics); [check demos for coverage and action consistency](https://ar5iv.labs.arxiv.org/html/2306.02437).

## Cost: measured on one RTX 5080

Machine: RTX 5080 (16 GB, driver 580), 16 logical CPUs, 123 GiB RAM. Settings: 32 spp, 256 film, the 2026-12-12 lighting and materials. The training numbers come from 2 demos; with 20 demos only the startup and the GPU-resident dataset grow. Step times exclude startup: each is the difference between a short run and a longer run.

| Job | Time per step | Startup | Peak GPU memory | Notes |
|---|---|---|---|---|
| Collect (both stacks) | 0.65 s | ~40 s | 2.3 GB | physical render 0.33 s, fast 0.15 s; 2 of 2 demos succeeded |
| Eval, physical | 0.33 s | ~26 s | 2.3 GB | host RSS 7–9 GB |
| Eval, SmolVLA | about the same | ~35 s | 3.5 GB | includes the LeRobot worker |
| Train ACT, `s0_rgb` / `all` | 0.018 s / 0.042 s | ~3 s | 1.6 / 2.7 GB | + ~0.3 GB per image for 20 demos |
| Train Diffusion, `all` | 0.090 s | ~3 s | 7.2 GB | |
| Train SmolVLA, frozen SigLIP, 1 / 6 cameras | 0.069 s / 0.28 s | ~10 s | 3.1 / 7.0 GB | |
| Train SmolVLA, trainable SigLIP, 1 / 6 cameras | 0.12 s / out of memory | ~10 s | 6.1 / > 15.5 GB | exit 3 at 15.6 GB |

How parallel jobs on one GPU scale:

| Parallel jobs | ACT `all` | ACT `s0_rgb` | Diffusion `all` | SmolVLA `all` frozen | Eval |
|---|---|---|---|---|---|
| 1 | 23.8 steps/s | 55.1 | 11.1 | 3.6 | 3.0 steps/s |
| 2 | 24.5 | 57.5 | 10.8 | 3.6 | — |
| 4 | 24.7 | 60.2 | out of memory | — | 8.1 (2.7×) |

- **Training.** One job already saturates the GPU. Parallel training jobs share it without adding throughput.
- **Eval.** Evals wait on CPU physics and render latency, so they scale until the CPU or the memory runs out.
- **Crash at 8 evals.** Eight evals at once on the 16 GB card crashed two of them with a Dr.Jit `CUDA_ERROR_LAUNCH_FAILED`, because the card was full. The driver's memory budget allows 5 on this card, and it treats that message as out-of-memory.

## Time: measured in the one-seed grid

Wall time, 2026-12-13 12:04 (first demo) to 2026-12-14 05:14: 17 h, including a pause while the second version of the code was tested. The RTX 5080 ran 130 jobs and the RTX PRO 6000 ran 184, with up to 4 at once on the latter.

| Job | RTX 5080, median min (max) | RTX PRO 6000, median min (max) |
|---|---|---|
| Train ACT | 13 (21) | 12 (24) |
| Train Diffusion | 21 (23) | – |
| Train SmolVLA | – | 64 (154) |
| Eval ACT, 30 episodes | 7 (20) | 8 (30) |
| Eval Diffusion / SmolVLA | 20 (33) | 14 (33) |
| Collect 50 demos | 190 | 129 |

Other jobs shared the GPU, so these are not the times of a job alone. `scripts/experiments/tune_jobs.py` measures how many jobs to run at once.

## Render settings (Gate 3)

The sweep ran with the glossy materials and the old lighting (2026-12-11). Neither is current, and it has not been rerun.

- **Sweep.** RGB PSNR and DoLP error of the 128 × 128 policy input, against a 1024 spp reference rendered on a 512 film, at 3 seeds.
- **PSNR is Monte Carlo limited:** about +3 dB for each doubling of samples per policy pixel. No setting reached 35 dB.
- **Chosen setting.** The user fixed 32 spp, then chose the 256 film on 2026-12-12.

| Film | spp | RGB PSNR | DoLP error | Physical stack time |
|---|---|---|---|---|
| 256 | 32 | 19.9 dB | 0.012 | 464 ms |
| 512 | 32 | 25.9 dB | 0.0065 | 1712 ms |

## Results

Measured on 2026-12-13 and 14. Successes are out of 30 episodes per cell. "Coverage" is the mean share of the goal that the T covers at the end. Differences are paired by start pose. ± is a 95 % half-width: over training seeds where three seeds exist, otherwise over start poses.

**How to read this.** A gain is a *finding* if it has the same sign for all three training seeds. Everything with one seed is a *lead*. This rule is weak: with 7 sensor sets, chance alone gives about one or two such patterns per sensor version.

### ACT, three training seeds

| Sensors added to RGB | Fast: seeds 0 / 1 / 2 | Sum of 90 | Physical: seeds 0 / 1 / 2 | Sum of 90 | Coverage against RGB alone, both versions |
|---|---|---|---|---|---|
| none (`s0_rgb`) | 16 / 19 / 24 | 59 | 17 / 20 / 19 | 56 | – |
| `events` | 26 / 24 / 25 | 75 | 25 / 28 / 26 | 79 | +10.7 ± 10.3 |
| `stereo_imu` | 24 / 25 / 24 | 73 | 24 / 24 / 25 | 73 | +7.5 ± 10.7 |
| `all` | 24 / 26 / 25 | 75 | 19 / 24 / 24 | 67 | +6.7 ± 6.1 |
| `imu` | 23 / 23 / 18 | 64 | 13 / 22 / 20 | 55 | +1.5 ± 15.0 |
| `itof` | 14 / 21 / 24 | 59 | 18 / 15 / 22 | 55 | −1.5 ± 8.1 |
| `stereo` | 20 / 19 / 16 | 55 | 24 / 23 / 17 | 64 | −2.3 ± 9.2 |
| `stokes` | 18 / 16 / 18 | 52 | 12 / 14 / 17 | 43 | −8.0 ± 10.3 |

Between training seeds, success has a standard deviation of 9 points and coverage 6 points. Seeds 0 and 1 ran on one machine and seed 2 on the other.

### Diffusion and SmolVLA, one training seed

| Sensors added to RGB | Diffusion fast / physical | SmolVLA fast / physical |
|---|---|---|
| none (`s0_rgb`) | 22 / 21 | 20 / 20 |
| `events` | 23 / 21 | 24 / 26 |
| `all` | 17 / 22 | 24 / 26 |
| `stereo` | 19 / 21 | 24 / 23 |
| `itof` | 18 / 19 | 15 / 17 |
| `stokes` | 19 / 10 | 21 / 24 |

### ACT trained and tested in a hard condition, one training seed

| Sensors added to RGB | Camouflage, fast / physical | Dim, fast / physical |
|---|---|---|
| none (`s0_rgb`) | 13 / 15 | 20 / 18 |
| `events` | 21 / 20 | 21 / 12 ¹ |
| `stereo_imu` | 24 / 23 | 25 / 20 |
| `all` | 24 / 23 | 23 / 21 ¹ |
| `imu` | 21 / 20 | 22 / 19 |
| `itof` | 18 / 13 | 18 / 11 |
| `stereo` | 18 / 20 | 21 / 16 |
| `stokes` | 12 / 14 ² | 20 / 8 |

¹ These demos have an emulator fault in 5 % of the steps ([sensor notes](../sensors.md), open issue 10). ² Physical polarization is blank here, because the camouflaged T is matte. This cell is a control: an extra image encoder with an empty input gives 14 against 15 for RGB alone, so the gains above do not come from the larger network.

### Same policy, both machines

The `s0_rgb` physical checkpoint of seed 0 got 17 of 30 on one machine and 16 on the other. Coverage differed by 3.3 ± 4.4 points. Three episodes changed between success and failure. This tests evaluation, not training.

## RQ1 and RQ2

### RQ1: which measurements help, and when?

- **Finding: events help ACT.** Success rises over RGB alone in all three seeds, with fast and physical sensors: 154 of 180 against 115 of 180. Coverage rises in five of the six comparisons; the sixth is −0.7 points. For SmolVLA the direction is the same (+4 and +6 successes). Diffusion shows no clear gain (+1 and 0).
- **Finding: all sensors together help ACT over RGB alone,** in all six comparisons of success and of coverage.
- **Finding for physical sensors only: stereo with IMU.** With fast sensors the gain disappears in seed 2.
- **No finding for stereo, iToF or IMU alone.** Their sign changes between seeds.
- **Polarization did not help ACT or Diffusion.** Physical `stokes` had fewer successes than RGB in all three ACT seeds. In this room only the T polarizes light, so this says little about polarization in general. SmolVLA shows no loss.
- **Lead: hard conditions raise the value of other sensors.** With a camouflaged T, `stereo_imu` gains 15 ± 10 points of coverage over RGB, fast and physical alike, and `all` gains 12 ± 11 and 15 ± 11. In dim light no physical sensor set beats RGB clearly.
- **Lead: no sensor survives a change it was not trained for.** Policies trained in the normal room and shown the camouflaged T scored 0 or 1 of 30. Only fast `itof` did better, with 9.
- **Do more sensors hurt? Compared with the best single sensor, perhaps.** Physical `all` is below physical `events` in all three seeds (67 against 79 of 90). `events` was picked after seeing the scores, so this comparison is biased against `all`. With fast sensors the two are equal.
- **Lead: redundancy must be trained.** Without stereo, the `all` policy falls from 24 to 1 (fast) and from 19 to 0 (physical). Trained with sensors randomly switched off, it reaches 21 and 24 without stereo, and 27 and 25 without RGB.
- **Lead: all sensors together need fewer demos, down to a limit.** With 20 demos `all` gets 21 and 20, against 7 and 10 for RGB alone. With 10 demos the gain remains for fast (16 against 11) and is gone for physical (7 against 10).

### RQ2: does measurement fidelity become performance?

The RQ2 comparison trains and evaluates ACT separately within each sensor
version. A controlled follow-up pairs demonstrations, starts and training seeds
and matches samples per pixel across sensor versions.

- **In the normal room, no overall effect was found.** Physical minus fast, over all 8 ACT conditions: −2.8 ± 5.7 points of success and −2.6 ± 7.8 of coverage over three seeds. One seed each of Diffusion (+0.2 ± 3.8 coverage) and SmolVLA (+1.5 ± 3.1) agrees. An effect smaller than about 6 to 8 points would not have been seen.
- **One exception: `all`.** ACT did worse with physical than with fast sensors in all three seeds (67 against 75 of 90).
- **Lead: fidelity matters in dim light.** Physical sensors score 8.9 ± 6.2 points of coverage below fast ones, and 9.6 without the two cells with the emulator fault. In camouflage the difference is +0.2 ± 2.7. So a study on fast sensors alone would be too optimistic in the dark.
- **Lower action error goes with higher success, loosely.** Over the 48 ACT cells, the rank correlation of held-out action error and successes is −0.43.

### Supplementary cross-version transfer

Switching the sensor version at evaluation reduced success most with `all`,
`itof`, `stokes` and `events`. The `all` condition scored 9 for fast to
physical and 0 for physical to fast. RGB alone scored 16 and 19, respectively.

### Limits

- **Not covered:** transparent and reflective objects, occlusion, held-out objects and materials, sensor saturation and motion artifacts. One room, one task, no real robot.
- **Polarization** reaches only the T in this room, and has no sensor noise, so its result in dim light is too good.
- **Events in dim light** depend on an assumed exposure. They do not show that event cameras fail in low light (open issue 11).
- **iToF** is ignored by the `all` policy: swapping its input moves the action by 0.13–0.14 mm.
- **Training length.** The held-out error still fell by about 3 % between 10 000 and 12 500 steps.
- **Studies and the other two policies have one seed.** The spread between seeds is 9 points, or about 3 of 30 episodes, so a gap of a few episodes means nothing.

### Next experiment

1. Repeat dim light and camouflage with seeds 1 and 2 for `s0_rgb`, `events`, `stereo_imu` and `all`. They hold the strongest leads for both questions. Collect the dim demos again with the fixed emulator.
2. Add a transparent or glossy T on a polarizing counter. That is the condition in which polarization and iToF should differ most from RGB.
3. Train every multi-sensor policy with modality dropout.
