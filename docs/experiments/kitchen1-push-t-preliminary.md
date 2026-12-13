# Experiment: kitchen1 push-T preliminary sensor study

Config: [`configs/experiments/push-t-kitchen1-prelim.yaml`](../../configs/experiments/push-t-kitchen1-prelim.yaml).
Driver: [`scripts/experiments/kitchen1_grid.sh`](../../scripts/experiments/kitchen1_grid.sh), which calls [`grid.py`](../../scripts/experiments/grid.py).

**Status (2026-12-12): recipe fixed on `s0_rgb`; the full grid has not finished.** The first grid reached 1 success in 190 eval episodes (38 of 48 cells). Its scores say nothing about the sensors, for the reason below. With new demos, 50 of them, and longer training, ACT and Diffusion each reach 5 of 10.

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

The grid is 3 policies × 8 conditions × 2 sensor versions = 48 cells, in kitchen1, with one training seed (0).

- **Policies.** ACT and Diffusion Policy are faithful ports with a ResNet-18 stem per sensor, trained from scratch. SmolVLA gets one camera per image sensor. Its SigLIP encoder is trainable for every condition. If that runs out of memory, it is frozen for every condition, and the run records that.
- **Conditions.** `s0_rgb`, `stokes`, `stereo`, `imu`, `itof`, `events`, `stereo_imu`, `all`.
- **Versions.** Physical: Mitsuba renders at 32 spp, VisionSIM iToF, events and IMU, and a camera noise model. Fast: 1 spp renders and idealized sensors. Both feed the same policy input layout.
- **Data.** 50 successful expert demos (seeds 0–49) and 6 held-out demos (seeds 500–505) that no policy trains on, each 125 control steps at 20 Hz. T start jitter is ±2 cm in xy and ±0.17 rad in yaw, seeded.
- **Training.** 31 250 steps at batch 8 (40 passes over the demos). All three policies warm up and then decay the learning rate. `metrics.json` holds a hash of the demos each checkpoint saw.
- **Eval.** 30 episodes per cell in synchronous mode. In our three 31 250-step tests, coverage differences per start pose between two policies had a standard deviation of 0.46–0.61. That gives a 95 % half-width of about 33 points with 10 episodes, 19 with 30 and 15 with 50. Eval seeds are offset by 10 000 from collect seeds.
- **Success.** The T covers at least 80 % of the goal outline at the last step.
- **Rendering.** Every wrist camera renders a 256 × 256 film, box-averaged to the 128 × 128 policy input. The film was 512 until 2026-12-12; it was halved to save render time.
- **Scene.** The room is matte (bundle materials). The T is half diffuse orange, half smooth copper. Each room has a calibrated area light (`docs/sensors.md`, Lighting). Physical polarization is therefore weak in kitchen1 (`docs/sensors.md`, open issue 1).

## Studies that answer the research questions

The 48 cells alone cannot answer RQ1 and RQ2: they have one training seed, every sensor always present, one amount of data and one easy room. These studies run after the grid, in the same folder (`--studies cross,camouflage,drop,samples,seeds`).

| Study | Question | What runs | New trainings | New evals |
|---|---|---|---|---|
| `cross` | RQ2: does a policy trained on fast sensors work on physical ones? | Every checkpoint on the other sensor version, against the policy trained on that version | 0 | 48 |
| `drop` | RQ1: redundancy and sensor loss | ACT `all`, with and without modality dropout (0.3, RGB included), with each sensor missing in turn | 2 | 26 |
| `samples` | RQ1: sample efficiency | ACT on 10 and 20 demos for `s0_rgb`, `stereo`, `itof`, `all`; 50 demos come from the grid. Same number of steps | 16 | 16 |
| `seeds` | Is a gain larger than the training noise? | ACT, all 16 cells, training seeds 1 and 2 | 32 | 32 |
| `camouflage` | RQ1: which sensors survive an RGB failure? | The ACT checkpoints, with the T in the counter's matte colour at eval | 0 | 16 |

Two perceptual challenges need their own demos and their own run folder, because the policy must train in them:

```bash
scripts/experiments/kitchen1_grid.sh --policies act --set sensors.challenge=camouflage --run-dir <runs>/camouflage
scripts/experiments/kitchen1_grid.sh --policies act --set sensors.challenge=dim --run-dir <runs>/dim
```

- **Dim** is refused at eval only. Images are in radiance units, so a policy trained in the lit room would get inputs 200 times smaller. That tests the scaling, not the sensor.
- **Why ACT only, outside `cross`.** It is the cheapest policy to train. A result from these studies is about ACT until it is repeated on another policy.
- **A gain counts as a finding** only if its sign is the same for every training seed. The interval over start poses alone is not enough.
- **Still missing:** transparent and reflective objects, where depth sensors fail. The room is matte for now.

The design follows published work: [policies lose performance when a sensor disappears unless training drops sensors too](https://proceedings.mlr.press/v270/skand25a.html); [extra sensors can hurt when there is little data](https://arxiv.org/html/2603.28422); [simulated sensor noise decides whether a depth policy transfers](https://huggingface.co/papers/2509.02530).

## How to run

On a prepared machine (see [`docs/setup.md`](../setup.md), "New machine"):

```bash
uv run python scripts/setup/check_machine.py        # every line ok
make smoke                                          # 80 scripted steps under Isaac
scripts/experiments/kitchen1_grid.sh --dry-run      # list the 98 jobs
scripts/experiments/kitchen1_grid.sh                # collect, 48 trains, 48 evals, report
```

- **Where output goes.** The run lives in `$SENSOR_SIM_OUTPUT_DIR/push-t-kitchen1-prelim/grid/`. Rerun the same command to resume. Logs are in `grid/logs/<job>.log`. Status, wall time and peak memory per job are in `grid/state.json`.
- **GPU use.** The driver uses every visible GPU and fills up to 90 % of each card's memory (`--gpu-fraction`).
- **SmolVLA recipe.** SmolVLA runs out of memory with a trainable SigLIP on a 16 GB card. There, pass `--freeze-vision` to skip the attempt. Otherwise the driver switches to frozen by itself when SmolVLA runs out of memory alone on the GPU, then retrains the SmolVLA cells.
- **Held-out demos.** Put `transitions.json` and `observations.npz` of demos with other seeds in `<run>/episodes_heldout/kitchen1/`. Make them with `sensor-sim collect --config <config> --run-dir <other run> --set collect.episodes=6 --seed 500`. Without them the probe runs on the training demos only.
- **Report.** `report` writes `report/` at the end. Copy the finished run with `make publish-run RUN=<run dir>`.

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

## Time estimates

These tables are for the first recipe: 20 demos, 12 500 steps, 5 eval episodes. The current recipe trains 2.5 times as many steps and evaluates six times as many episodes.

The 5080 totals come from the per-step times above, summed over the conditions. They assume ACT and Diffusion step time grows linearly with the number of images, and SmolVLA's with the number of cameras. Diffusion at one image was not measured; it is assumed to scale like ACT.

| Stage (12 500 steps per cell) | RTX 5080, measured rates |
|---|---|
| Collect, 20 demos | 0.6 h |
| Train ACT, 16 cells | 1.4 h |
| Train Diffusion, 16 cells | 3.0 h |
| Train SmolVLA, 16 cells, frozen SigLIP | 7.3 h |
| Train SmolVLA, 16 cells, trainable SigLIP | 12.8 h (extrapolated; does not fit on 16 GB) |
| Eval, 48 cells × 5 episodes | 3.2 h serial, ~1.2 h at 2.7×; runs during training |

On the 5080 the grid takes about 13–15 h, all with a frozen SigLIP. Training runs back to back, because parallel training does not add throughput. Evals run next to the training and slow it somewhat.

**RTX 6000: not measured; scaled from spec sheets.** Training is compute-bound, so it should speed up roughly with FP32 throughput:

- **RTX 5080:** 56 TFLOPS FP32, 960 GB/s.
- **RTX 6000 Ada:** 91 TFLOPS, 960 GB/s, 48 GB. Assumed 1.2–1.6× faster.
- **RTX PRO 6000 Blackwell:** about 126 TFLOPS, 1.8 TB/s, 96 GB. Assumed 1.8–2.2× faster.

| | RTX 6000 Ada (48 GB) | RTX PRO 6000 Blackwell (96 GB) |
|---|---|---|
| Training, SmolVLA SigLIP trainable (17.2 h at 5080 rates) | 11–14 h | 8–10 h |
| Training, SmolVLA SigLIP frozen (11.7 h at 5080 rates) | 7–10 h | 5–6.5 h |
| Collect and the eval tail | ~1 h | ~1 h |
| **Grid, SigLIP trainable** | **12–15 h** | **9–11 h** |

Can parallel jobs on that GPU cut training time? Not much, on this evidence: on the 5080, 2–4 parallel training jobs added 0–9 % throughput. A bigger card has more SMs, so small batch-8 jobs may leave some room. The driver packs jobs by memory, so it will use any such room by itself. What parallelism does buy on a 48 or 96 GB card:

- **Evals leave the critical path.** Each eval needs about 2.6 GB and 3 CPU cores. 6–10 evals fit next to the training, so the CPU core count of the new machine is the eval limit.
- **A second GPU halves training time.** `grid.py` spreads jobs over every visible GPU.
- **Changing the recipe** would also save time, but it changes the experiment. SmolVLA training is 74 % of the trainable-SigLIP total. Fewer SmolVLA steps (`--smolvla-steps`) or a larger batch would shorten it.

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

Pending: the full grid run.

## RQ1 and RQ2

Pending: the full grid run.
