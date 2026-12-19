# Phase 2 — Baseline and validation

[December 17 meeting answers and open items](meeting-answers.md)

December 17, 2026 HST. [Plan](implementation-plan.md) · [Phase 1 audit](phase-1-system-and-parameters.md) · [Evidence](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/)

Run roots for this workstation are listed in the plan. P is the new phase2 directory under O. A is the evidence directory linked above. The previous X and Y remain intact. Keep the fresh training campaign canceled. No new policy fits are requested.

## P2.1 — Frozen ACT and end-to-end timing

The validation scripts now resolve checkpoints and reference evaluations from X/runs and the registration from X. Detached cfbd179 matches the original sensor hash. P/env sets PYTHONPATH explicitly and disables uv syncing. P/check.py verifies weights before evaluation, uses only eval jobs and checks target provenance and exact paired starts. P/run runs two one-episode checks, four serial timing jobs and twelve evaluations. Each timing cell used eight starts, 16 replans per start. Only the first call was removed. The clock includes capture through CPU action availability, excluding physics and actuation.

| Input | Film / spp | Cold ms | Warm median ms | Warm p95 ms | Over 50 ms |
|---|---|---:|---:|---:|---:|
| RGB | 256/64 | 1708.6 | 28.08 | 29.19 | 0/127 |
| RGB | 128/32 | 1706.5 | 12.22 | 13.22 | 0/127 |
| RGB and polarization | 256/64 | 3717.6 | 110.67 | 146.06 | 127/127 |
| RGB and polarization | 128/32 | 3666.3 | 42.18 | 53.88 | 11/127 |

[Timing JSON](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/latency.json). The two changes together reduce median multimodal latency by 61.9%. The 128/32 p95 still misses 50 ms. At 500 Hz physics, 25 ticks per action give 20 Hz control. Eight executed actions give a 400 ms replan window or 2.5 Hz. A 390 ms sensing allowance assumes 10 ms for everything else. This is a synchronous simulation, so passing a chunk budget cannot establish delay robustness.

## P2.2–3 — Profiling interpretation

The previous six-sensor chart assigned every unmatched exclusive span to “Scene update, resize”. This included dispatch and other residual work. Both backend mi.render spans wrap np.array, so their wall time includes host readback. The corrected chart separates apply_snapshot (including params.update), policy packing and residual time. Scene update writes camera, robot and T transforms into Mitsuba and commits changed parameters. Packing converts films into 128 px policy channels, including box averaging larger films. A full-stack pack cannot serve as an exact RGB-only resize measurement.

SensorSession.measure_pair executes selected camera jobs serially before encoding. RGB and iToF share the central physical render. Fast polarization and iToF consume the fast RGB pass. Stereo uses two eyes, events require fixed-seed brightness, IMU uses pose history. Fast and physical render separate films even at equal spp. Both RGB and stereo use similar transport, with camera noise added to physical and a normals AOV on the fast path. Live observation streaming can overlap work with action execution. Do not sum nested stage clocks or add a shared film twice.

The P/bench.py replay uses the checked 62000 trajectory, raised plastic left, 20 warmups, 100 samples, no p99. The second half has exclusive span instrumentation. Compare halves cautiously because the robot moves. GPU utilization and memory samples are device-wide, process CPU is in single-core percent, RSS high-water and threads are process values. Saving Stokes measures a file write, not file-based IPC. Initial probe.jsonl overlapped evaluation and must be excluded.

## P2.5 — Task validity

The original 52/76 retained demos formed 13 complete quartets. Validation and probe test each had two and five quartets respectively. Offset-v4 changes the T relative to the goal and shares the initial hand within each quartet. The simulator checks support, collision bounds, reach and settled state. Historical blind goal estimates achieved 2/128 and the strongest fixed offset achieved 20/128. Those controls leave some residual predictability. They do not establish state-only ACT performance or rule out overfitting.

Historical expert 114/128. All 14 failures were sideways (9 right, 5 left), median position error 5.55 mm and median yaw error 0.28°. Six failed development traces ended 3.60–5.87 mm beyond the target along the push direction. Contact lasted to at least step 119. This motivates the [prespecified brake comparison](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/expert-protocol.md). No changes to historical labels or ACT.

## P2.6 — Measurement evidence

- RGB. For 50,000 samples per level at unit full well, input 0.1 produced mean 0.09998 and SD 0.00320. Input 0.5 produced mean 0.50006 and SD 0.00706. At twice full well every pixel saturated. This tests the assumed camera model.
- Stereo. Analytic projections with the actual wrist poses found 4.70 px vertical disparity on the left oblique view at 0.2 m. Naive horizontal triangulation overestimated depth by 49.9 mm. The rectified 18 mm axis reduced vertical disparity to numerical zero. Use per-view FOV and film width. This tests projection, not image matching accuracy.
- Polarization. A 721-angle analytic sweep recovered DoLP and wrapped AoLP within 2e-16. Use signed Stokes coordinates relative to the wrist. Prior 128/32 visibility passed 256/256 resets with zero RGB difference and at least 40 changed pixels. Two of eight push checks still fell below 20. The engineered retarder is a positive control. The policy representation stays unchanged.
- iToF. The four valid prescribed paths matched the phasor model within 0.043 mm. An 8 m path wrapped to 0.505 m. Zero amplitude yielded invalid depth. These are synthetic path tests, not full scene multipath.
- Events. Zero static events with shot noise disabled. A moving bar crossed the center without a center ON event at one sample, versus about 22.5 ms at 256 substeps. v2e warns of inaccurate low-pass updates at coarse sampling. In a monotonic edge scene both frame differences and event counts located motion. This is an alternative explanation for apparent gains. Shuffled and zero controls need separate policy evidence before causal claims.
- IMU. Compared 50 physical emulations per 25-pose trace against analytic rest, 1 m/s, 2 m/s² and 1 rad/s. Stationary reference reads +9.8 m/s² along Z. Maximum stationary per-axis RMSE was 0.197 m/s² and 0.029 rad/s. No long-term drift or real calibration claim.

## P2.7 — Cost and convergence

Run uv run python scripts/experiments/training_cost.py '{}' for nine illustrative rates. Supply measured complete-stack throughput and measured efficiency when modeling parallel workers. The sample defaults are assumptions. For one view the training bank contains 52 × 125 = 6,500 observations. 12,500 updates × batch 8 consume 100,000 examples (15.38 dataset equivalents). No extra rendering is required for reuse. The reference 18 fits and 30 evaluations took 9,496 s from first launch to last finish including overlap, excluding collection. Median fit time was 345.8 s for RGB and 397.7 s for multimodal. This measures a fixed budget. Convergence requires independent held-out learning curves.

| Complete observations/s | 1 | 2 | 2.5 | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Render seconds for 6,500 | 6500 | 3250 | 2600 | 1300 | 650 | 325 | 216.7 | 130 | 65 |

Keep the 128/32 development setting. Do not attribute the combined cost change separately to resolution or spp. Optimization methods, model surveys, benchmark reviews and frontier-model access remain Phase 3 deliverables.

## Paired results and release decision

[Meeting figure](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/meeting.png) · [12 comparisons](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/frozen.json) · [Grouped uncertainty](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/effect.txt)

Both smoke checks, four timing jobs and twelve frozen jobs passed. Each row pools 3 fixed training seeds × 2 views × 128 starts. The 95% intervals jointly resample 32 related start quartets 10,000 times and keep the training seeds fixed.

| Input | 256/64 → 128/32 successes | Change in pp [95% interval] | Coverage | Position mm | Yaw degrees |
|---|---|---|---|---|---|
| RGB | 46 → 1 of 768 | −5.86 [−8.46, −3.65] | 36.21 → 19.18% | 38.97 → 55.26 | 24.85 → 31.47 |
| RGB + polarization | 95 → 34 of 768 | −7.94 [−10.94, −5.08] | 49.18 → 37.69% | 25.44 → 27.77 | 12.76 → 14.65 |

All twelve cells lost success. Preserve 256/64 for using these weights. Keep 128/32 for development and controlled transfer diagnostics. The performance of training at the lower budget remains unknown. No new training was launched. Do not use the historical expert failure to invalidate the paired observation change or the improved expert to retroactively qualify the old campaign.

On 1,000 matched validation frames from each view, mean absolute horizontal RGB differences rose from 0.00958 to 0.02199 left and 0.00975 to 0.02236 right. The original 256 px film averaged four pixels after camera noise. The 128 px film removes that averaging and halves spp. This is a plausible shift, not a causal isolation of noise. Polarization mean absolute change between settings was below 0.001 on both views.

Reanalysis of ACT traces found contact on 740/768 RGB and 764/768 multimodal 128/32 trials (force above 0.001 N). Failed episodes ending more than 5 mm beyond the goal along the start-to-goal axis rose from 144 to 299 and 190 to 402 respectively. Lateral misses above 5 mm rose from 532 to 538 and 361 to 493. Categories overlap. At 128/32, 59 RGB and 147 multimodal failures had already reached 80% coverage before episode end. These diagnostic thresholds describe trajectories, not new task predicates. The primary concern is stopping and trajectory correction. The evidence does not isolate encoder overfitting.

## P2.2–3 measured results

[66 replay runs and resource samples](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/sensor-times.csv). For each film and stack, all 12 supported subsets were screened. All six together and RGB with polarization each had three memory repetitions. One additional physical all-six run saved Stokes to disk per film size. Only repetition zero used diagnostic spans for its last 50 frames. No concurrent GPU compute was scheduled for these runs. Device sampling every 500 ms misses some short runs. Unmeasured CSV cells are blank. Process timing includes encoding and excludes ACT and physics.

| Stack | Film | Median / p95 ms, rep 0 | Hz | GPU mean % | Device memory peak MiB | Update / pack ms, last 50 means |
|---|---|---:|---:|---:|---:|---:|
| Physical | 128/32 | 79.05 / 81.96 | 12.97 | 51.7 | 794 | 25.92 / 0.70 |
| Fast | 128/32 | 45.38 / 47.82 | 22.35 | 57.3 | 796 | 20.57 / 0.72 |
| Physical | 256/64 | 321.31 / 351.64 | 3.20 | 70.6 | 928 | 26.37 / 6.23 |
| Fast | 256/64 | 175.75 / 194.26 | 5.86 | 81.8 | 930 | 20.74 / 5.40 |

At 128/32 physical RGB and stereo cost 12.19 and 23.45 ms versus fast 10.74 and 20.90 ms. Both stacks still pay for one or two nearly identical render calls. Polarization alone cost 23.66 versus 12.27 ms. Adding it to RGB cost 35.79 versus 12.38 ms total because fast polarization reuses RGB. Full physical memory-only medians across the two uninstrumented repetitions were 78.29 and 78.09 ms. The file-write run reached 87.95 ms. At 256/64 the corresponding figures were 320.72, 321.56 and 346.03 ms. Only one file repetition was run, so the difference is indicative. Full-stack instrumentation changed the median by less than 1 ms against the uninstrumented repeats. Optimize transform commits before packing at 128 px. At 256 px transport dominates.

## P2.4 — Native RGB baseline

[Paired images](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/native.png) · [Measurements](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/native.txt)

An experiment-only USD camera and RGB annotator ran inside Isaac Sim in RaytracedLighting mode, without changing the production renderer. The wrist basis, position, horizontal FOV and square 128 px output came from the same raised-plastic-left packet used for Mitsuba at 32 spp. Step 0, 25, 83, 93 and 124 cover reset, approach, contact, pushing and finish. Six projected camera-ray points agreed with the USD camera matrix within 0.000004 px. This analytic check does not establish pixel-level correspondence of all scene assets.

Each pose used 6 warmups then 20 repeats. Native render and annotator readout medians were 3.33–3.38 ms versus 9.93–12.52 ms for Mitsuba snapshot application, RGB and auxiliary buffers. Repeated frozen poses permit caching. These rates exclude physics, policy, downstream emulation and initialization. RTX used a dome light, default USD shading and native display processing. Mitsuba used its own scene materials and lighting, with sRGB conversion for comparison. Differences are visible on the arm, work surface and T. PSNR 8.26–9.69 dB and global channel-mean SSIM −0.026 to 0.167 are descriptive. Do not interpret the faster camera as a quality-equivalent replacement or the backend cost difference as solely IPC.

## Additional sensor and cost checks

Real replay of 120 action intervals on seed 62000 produced 101,032 physical events at 20 Hz versus 93,625 with only every eighth observation. At 2.5 Hz pixel event count correlated 0.542 with absolute RGB changes, dropping to 0.057 with a one-window temporal shift. Eight interpolated samples yielded 101,236 events and correlations 0.456 and 0.056. Timestamps never exceeded the respective packet time. Coarse sampling triggered v2e low-pass warnings. Event counts can reflect scene motion even at low observation frequency. The frame-difference control is essential. No comparative event-policy fits were run.

The iToF test at reset showed why circular and ordinary errors must both be reported. For positive reference depths below 1 m, direct-return median error was 9.87 mm, ordinary MAE 156.73 mm and circular MAE 29.74 mm. 1.78% crossed half the 7.495 m range. Optional indirect return did not consistently improve error. The polarization coupon yielded signed S1/S0 near +1 at 0°, −1 at 90° and zero with no sheet. Hardware calibration remains deferred.

The cost model predicted held-out capture duration from validation throughput within 0.05% and 0.52% for the reference, 6.04% and 20.26% for the lower-cost render campaign. That last miss exceeds 15%. Use separately measured end-to-end capture_hz for each workload and concurrency condition. Do not forecast from isolated rendering time alone. Held-out training seed 2 duration was underestimated by 9.62% for RGB and 6.94% for polarization using seeds 0–1. The calculator reports empirical deadline misses only when latency samples are supplied.

## P2.5 outcome — Expert qualification and leakage

| Controller | Development bank 62000–62075 | Independent bank | Result |
|---|---:|---|---|
| Original | 70/76 | 62500–62627 | 109/128, all 19 misses previously reached 80% |
| 2.5 mm brake | 10/76 | 62500–62627 | 20/128, reject |
| Latched withdrawal | 76/76 | 62700–62827 | 128/128, mean coverage 88.93% |

The brake capped contact pushes too early and most trials never reached the threshold. The follow-up keeps normal pushes until peak coverage reaches 84%, then commands four backward steps along the negative goal stem direction, six lift steps and a hold. All runs kept 125 steps and the final 80% predicate. Use [withdraw.py](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/withdraw.py) as the opt-in tested reference. Its main entry point requires --offset --mode true_pose to select the withdrawal experiment. This is simulator ground-truth feedback for the scripted expert only. Start a new trajectory identity if adopting it. Never give coverage to the learned policy. Exclude both reserved banks from future training. The development comparison is paired. Withdrawal used a distinct reserved bank after seeing the original failures, so no paired improvement estimate applies to the held-out results.

A leave-one-quartet-out ridge diagnostic on 128 ACT starts found identical initial joint vectors within each quartet. Direction accuracy was 25% from initial robot joints and 100% from the goal including yaw. Sign of the lateral offset was correctly predicted in 46.1% and 42.2% respectively. The goal reveals the push direction by design, but not the precise offset in this check. Continue to include goal-only controls. This is a diagnostic, not a trained state-only policy.

## Reproduction and scope

1. Use the original handoff for X, Y and O. On this machine P is O/phase2 and A is the linked evidence root. Preserve those runs. To reproduce, use a new scratch root, separate output names and an empty run folder. Do not run a training driver.
2. Frozen evaluation needs detached cfbd179, the configured .env and .venv, UV_NO_SYNC=1 and PYTHONPATH pointing first to the isolated scripts, X, then the detached src, repository root and scripts/experiments. Set X to the reference, Y to the **new** validation directory, H to its output directory. Inspect P/env and run as the local templates. Use check.py --timing --smoke --run, then --timing --run, then --run. Assert counts 2, 4, 12 and check parallel.json and comparison.json. Never source the stale original environment scripts.
3. For the other scripts use main 041a932 plus the reviewed working changes. Set PYTHONPATH to X, checkout root, src and scripts/experiments. Use P/mainenv as a machine-local example. Run benchmark scripts independently, with one thread for OpenMP. For Isaac use uv run python -m sensor_sim.cli.launch followed by native.py or qualify.py or withdraw.py. For each expert script pass a new JSONL output path followed by --offset --mode true_pose. The archived shell scripts document invocation order and expect machine-local env files. They are not standalone installers.
4. Preserve the original packet bank and reference checkpoint hashes. Analyses effect.py and actdiag.py take X and P. Use shift.py with X and original Y. Use summary.py and native_report.py with the destination directory. Source scripts and compact evidence are archived alongside the report. Inspect registry_tables.py and training_cost.py for the meeting exports and cost calculator.

## P2.8 — Scheduling decision

The physical 128/32 RGB plus polarization replay processed 28.32, 34.88 and 36.50 complete observations/s with one, two and three synchronized workers. Each worker completed 20 warmups and 100 timed observations on the same trajectory. **Use two workers for this replay workload**. Two achieved 95.54% of the best observed throughput. A third added 4.66%. This is a short single-workstation screen. Recheck before changing the production scheduler.

The 12 frozen evaluations took 2,400.4 s total (2,304 episodes/hour pooled), 9,841 worker-seconds, with a five-job cap. No failed attempts. The earlier mixed queue averaged 4.44 active jobs. Worker occupancy is not GPU utilization. Do not apply the replay choice to ACT fits. Historical paired worker checks are in the prior ACT review. New training-only and mixed fit sweeps were deliberately excluded to preserve the cancellation. No claim of an optimal fit count is made.

## Checks and limitations

- Registry, path, cost calculator, profile and sensor tests ran. The initial CPU run caught three checkout-specific evidence paths. They now refer to the configured results root. pytest now includes the repository root to resolve experiment modules consistently. Final CPU suite 475 passed, GPU selection 13 passed. Lint, typecheck and check-patches passed.
- Native camera and 612 physics-only expert trials exercised Isaac. The main checkout also passed make smoke (80 steps, isaac-2000). Blender checks were not rerun in this review. The two one-episode ACT checks used the provenance-compatible code.
- The original registry snapshot and 256/64 evidence remain immutable. Changes in this review include portable registry references, the meeting table exporter, chart labels, test discovery, cost calculator, tests and documentation. The profile figure script was already an untracked user file. Retain the user's other pending changes.
- Open follow-ups include repeatability of native timing with matched material assets, rendered disparity/occlusion accuracy, hardware-specific noise and IMU drift, sensor-specific attribution versus additional history, and ACT stopping. Hold out all qualification banks. Additional training, Phase 3 surveys and an optimizer implementation are outside this execution.

### Isolated timing follow-up

A diagnostic process wrapped the two Mitsuba calls to time conversion of the returned tensor separately. No edits to the production renderer. Full-stack means in milliseconds over 100 measured packets after 20 warmups:

| Film | Stack | Parameter commit | mi.render call | NumPy wait and copy | Pack |
|---|---|---:|---:|---:|---:|
| 128/32 | physical | 20.320 | 30.293 | 0.355 | 0.686 |
| 128/32 | fast | 16.181 | 18.706 | 0.257 | 0.710 |
| 256/64 | physical | 20.670 | 224.626 | 1.089 | 6.255 |
| 256/64 | fast | 16.258 | 131.658 | 0.667 | 5.397 |

The parameter commit is a subset of scene update. Host conversion time includes synchronization. It cannot measure all bus transfers or all GPU waits. At the checked snapshot, maximum fast versus physical raw RGB differences were 2.98e-8 and 3.87e-7 respectively. Event intensity differed by 0 and 0.000337. Preserve separate paths until sharing has passed temporal and sensor-level equivalence checks.
