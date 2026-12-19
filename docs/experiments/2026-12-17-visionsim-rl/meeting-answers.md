# VisionSim-RL | December 17 meeting answers

Updated December 18, 2026 HST. [Original brief](../12-17-26_experiment.md) · [Milestones](implementation-plan.md) · [Progress](progress.md) · [System audit](phase-1-system-and-parameters.md) · [Measured results](phase-2-baseline-and-validation.md) · [Research and surveys](phase-3-research.md) · [Infrastructure and pilot](phase-4-experimental-infrastructure.md)

## What was requested on December 17

[Transcript deliverables and evidence audit](dec17-deliverables.md) separates the closing requests from suggestions and later experiments. The rendering and sensor inventories, 11-policy comparison and 12-benchmark comparison are ready. The quick pretrained trial was later deferred. The slides are historical. Use the [versioned parameter table](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/act18/parameters.html) for the 158-entry main inventory and the separate 167 and 178 entry audit snapshots. Only five main entries carry verified status. Sharing the updated material with attendees remains unconfirmed.

The [easy RGB rerun](/mnt/scratch/cmoore/sensor-sim/runs/act18/easy.log) finished at 51/90 versus 56/90 historically. The [wider wrist view](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/act18/act-masks.json) eliminated complete goal loss in the sampled left approach replay (141/4,224 to zero), with reduced object scale. Closed-loop benefit is unknown. Both the fusion screen and right-view job timed out awaiting verified captures. These results supersede earlier dry-run notes.

**Question for the team.** Which physical effects can we remove at the lowest cost while keeping policy performance, sensor accuracy and latency within agreed limits? We have measured costs and sensitivity to changes. We have yet to establish a minimum sufficient fidelity.

**Update convention.** After each relevant implementation, test or decision, update the affected ID below and the progress log. Include date, settings, evidence link, uncertainty, limits and next test. Keep negative results. Mark an answer ready only for the scope measured. Preserve the original brief and dated evidence. The meeting needs the surveys even when implementation is deferred.

## December 18 decision and results

Use the visible raised T for general training. Reserve the engineered optical concealment for comparing RGB with RGB plus polarization. Broad optimization waits for a competent baseline. The absolute success floor, acceptable loss and deployment deadline remain open. See the [sensor method audit](sensor-method-audit.md) and the [sensor fixes report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md) (Phases A, B and C done and merged into main as `2fb49a5`, December 19; main is now at layout 8).

### Matched ACT on the concealed T

Each entry gives successes out of 768 (128 starts × two wrist views × three training seeds). The new fits used 52 successful demonstrations per view, 12,500 updates, batch 8, no modality dropout and 128 px at 32 spp. All 48 main jobs and 18 diagnostic jobs finished. [Results](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/results.json) · [Failure and removal checks](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/diagnostics.json)

| Input | Old 256/64 fit at 256/64 | Old fit at 128/32 | New 128/32 fit at 128/32 | New fit at 128/16 | New fit at 256/64 |
|---|---:|---:|---:|---:|---:|
| RGB | 46 (5.99%) | 1 (0.13%) | 37 (4.82%) | 45 (5.86%) | 29 (3.78%) |
| RGB + polarization | 95 (12.37%) | 34 (4.43%) | 93 (12.11%) | 78 (10.16%) | 80 (10.42%) |

The new runs recovered 4.69 and 7.68 percentage points versus historical transfer. Both training and RGB transport changed, so the individual contributions remain unknown. Both 16 spp intervals include zero. Equivalence remains unproven.

Adding polarization improved matched success by **7.29 percentage points** (95% grouped bootstrap interval 4.43 to 10.29, positive in all three seeds). Mean coverage rose from 35.11% to 48.18%. Mean position error fell from 41.17 to 25.96 mm and yaw error from 26.83° to 12.66°. Masking polarization at evaluation gave 0/768. This shows reliance on that input. Compare independently trained policies to estimate the benefit of adding it.

RGB can still see the robot and context. The goal predicts push direction. The optical cue passed all 256 reset views but weakened in two of eight push checks. RGB reached 80% coverage in 107 trials and lost it in 70. Multimodal ACT reached it in 219 and lost it in 126. Among multimodal failures, 375 ended over 5 mm off the lateral line and just 19 never touched the T. Categories overlap. The policy still needs precise lateral correction and stopping.

[Held-out pose probes](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/probes/) averaged six cell medians per input during pushes. RGB and combined image features gave 33.92 and 32.92 mm position error and 15.59° and 8.87° yaw error. Arm state alone gave 31.10 mm and 18.99°. Orientation showed the clearest difference. A probe measures decodable information. Only closed-loop controls can establish policy dependence.

From 10,000 to 12,500 updates, mean held-out x/y action errors changed from 2.65/1.91 to 2.62/1.88 mm for RGB and from 2.35/1.66 to 2.33/1.59 mm with polarization. Improvements slowed. These errors alone cannot establish task convergence.

### Expert quality and visible T

The original expert scored 114/128 in the earlier evaluation. Withdrawal initially scored 128/128 on different starts. On the same 76 training candidates the two scored 70 and 76. Both succeeded on all 52 retained starts. Failed demonstrations were excluded. The improved controller reads simulator coverage, backs away for four steps at 84%, lifts for six and holds. ACT receives no privileged coverage.

**Matched expert result.** On identical starts 70000–70127, the original scored 115/128 and withdrawal 128/128. Withdrawal gained 13 and lost none, a gain of 10.16 points (95% interval 5.47 to 14.84, 10,000 resamples of 32 shared quartets). The original rerun differed by one success from the earlier test. Mean final coverage went from 89.51% to 88.93%, position error from 1.99 to 2.17 mm and yaw error from 0.98° to 1.24°. Withdrawal cleared the threshold more consistently with slightly less precise mean placement. This qualifies the expert for testing. Whether ACT benefits requires a separate comparison. [Expert records](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/visible-t-2026-12-18/expert.json)

The [raised-plastic pilot](implementation-plan.md#evidence-to-preserve) used a solid gray plastic T with visible edges and highlights on a gray surface. Physical and fast stacks at 32 spp scored 11.46% and 9.38%. The retarder is a separate engineered target. The new [visible study](../../../scripts/experiments/visible_t.py) holds geometry and physics fixed. Red, teal, charcoal and white use matte finishes. Blue, gold, violet and orange use plastic with roughness from 0.18 to 0.48. One pose produced eight distinct RGB renders and an exact repeat. Each appearance occurs four times per push direction at evaluation. A fixed orange training control sees the same varied evaluation set. This tests a known palette. Unseen material generalization remains open.

The [follow-up study](../../../scripts/experiments/act_followup.py) pairs both views and three seeds. Left-view controls test masked state-only ACT, fixed orange training and frozen concealed-target checkpoints executing 8, 4 or 2 actions per replan. Compare original versus withdrawal on the first 52 starts, then 104 demonstrations and 12,500 versus 25,000 updates. All capture audits passed. Visible evaluations now group episodes by appearance to avoid rebuilding a graph on each reset. Records preserve execution order and restore paired seed order for analysis. [Campaign folder](/mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216/diverse18/)

### Visible T results

**Decision, December 18.** Keep varied appearance training for general ACT. The best visible RGB result was **91/384 (23.70%)** on the left view. This is an exploratory candidate. It still failed more than three quarters of trials. Prioritize alignment and recovery before the systematic fidelity sweep. Keep the original eight-action setting available for comparisons. Two actions improves on eight in this test, but its advantage over four remains uncertain and it requires about twice as many observations.

#### What changed success

All rows use the same 128 left-view starts and three seeds at 128/32. The table shows differences in percentage points against the preceding training row, except the final row which compares two actions against eight. Intervals are exploratory 95% grouped bootstrap intervals with 10,000 draws of shared start quartets. They condition on the three training seeds. These are unadjusted screening comparisons.

| Training appearance and expert | Demos | Updates | Actions per replan | Success | Paired change [95% interval] |
|---|---:|---:|---:|---:|---:|
| Orange, original | 52 | 12,500 | 8 | 14/384 (3.65%) | — |
| Varied, original | 52 | 12,500 | 8 | 41/384 (10.68%) | +7.03 [3.39, 10.42] |
| Varied, withdrawal | 52 | 12,500 | 8 | 30/384 (7.81%) | −2.86 [−6.77, 1.30] |
| Varied, withdrawal | 104 | 12,500 | 8 | 39/384 (10.16%) | +2.34 [−1.82, 6.51] |
| Varied, withdrawal | 104 | 25,000 | 8 | 64/384 (16.67%) | +6.51 [2.34, 10.94] |
| Same frozen weights | 104 | 25,000 | 4 | 81/384 (21.09%) | +4.43 [0.00, 8.85] |
| Same frozen weights | 104 | 25,000 | 2 | 91/384 (23.70%) | +7.03 [1.56, 12.76] versus 8 |

The fixed orange model succeeded only on orange (9/48) and red (5/48). With varied training, the 52-demo original model succeeded on all eight appearances. Failures with no contact fell from 172 to 27. The best 104-demo model scored between 9 and 14 successes per 48 trials for each appearance. Appearance and pose were paired across policies, but individual colors saw different poses. Avoid ranking materials from these counts.

The improved expert reliably passed the task, but switching demonstrations alone gave no clear ACT gain. Doubling the demonstration count at a fixed update budget also had an inconclusive effect. Longer training on 104 demonstrations helped all three seeds. In the longer run, held-out x/y action errors fell from 1.75/1.92 mm at 12,500 updates to 1.38/1.39 mm at 25,000. Yaw action error fell from 5.97 to 4.93 mrad. These are averages over three seeds. The longer run has its own learning-rate schedule. The data do not establish convergence.

Two actions versus four gained 2.60 points [−1.82, 7.03]. The two-action variant uses 63 replans over 125 steps versus 32 for four and 16 for eight. Switching from eight to two increased trials reaching 80% coverage from 105 to 148. Losses after reaching it rose from 41 to 57. Thus more trials reached alignment, while the fraction retaining it stayed near 61%. Of 293 failures at two actions, 59 were classified as rotated, 58 near misses and six never touched the T. Next inspect corrective actions around contact and terminal alignment, then replicate on the other wrist and fresh starts. Timing during parallel throughput runs cannot settle real-time feasibility.

#### Frozen concealed-target stopping test

| Input, left view | 8 actions | 4 actions | 2 actions |
|---|---:|---:|---:|
| RGB | 19/384 (4.95%) | 24/384 (6.25%) | 26/384 (6.77%) |
| RGB + polarization | 44/384 (11.46%) | 76/384 (19.79%) | 67/384 (17.45%) |

Against eight actions, multimodal ACT gained 8.33 points [3.39, 13.54] at four and 5.99 [1.04, 10.68] at two. The RGB intervals included zero. Keep the results specific to these weights and optics. The visible two- and four-action follow-up was added after seeing this screen.

#### Paired sensor and state controls

The 128/32 visible study reversed the sensor ranking. With 52 demonstrations per view and 12,500 updates, RGB scored 66/768 (8.59%) and multimodal ACT scored 33/768 (4.30%). The paired difference for adding polarization was −4.30 percentage points (95% interval −6.90 to −1.56). Both views and all three training seeds favored RGB. Average coverage was 38.05% versus 34.44%. The optical advantage on the concealed target did not carry over to this palette and training recipe. Material, cue visibility and data distribution differ across the studies.

State-only ACT scored 0/384 on the left view. It never reached 80% coverage. Left RGB scored 41/384 (10.68%), a paired improvement of 10.68 points (7.03 to 14.32). Knowing the direction alone was insufficient. This test establishes a benefit from visual input in this setup. It cannot distinguish which visual cues carry the gain.

The [report](../../../scripts/experiments/act_followup_report.py) uses terminal coverage from the evaluation record and includes terminal and pre-action samples in peak coverage. Trace samples precede the action. On left multimodal seed 0, start 70088 fell from 81.93% to 79.87% on the final action and counted as a failure. [Paired results and curves](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/visible-t-2026-12-18/visible-results.json)

### Rendering and the sensing budget

Loaded RGB, stereo, event, iToF and fast camera scenes use cuda_ad_rgb. IMU uses no camera. Only physical Stokes uses cuda_ad_spectral_polarized. Fast polarization uses normals. The policy consumes normalized linear polarization and degree of linear polarization. It has no spectral bands as inputs. Polarized transport matters. Wavelength sampling can still change the results through material and lighting response.

An experimental cuda_ad_mono_polarized film had 24 channels where the reader expects 26. Replicating intensity for the reader produced polarization tensor mean absolute differences of 0.000508 for concealment and 0.000381 for plastic, with maxima of 0.194 and 0.689. This covered five stages of one left-view trajectory. Validate target-region errors, multiple seeds, policy outcomes and isolated speed before switching production. No speedup has been established.

[Timing code](../../../src/sensor_sim/envs/timing.py) sets a 50 ms control tick at 20 Hz and allows one tick for policy inference after observations are ready. The streaming pipeline has 400, 200 or 100 ms between replans at 8, 4 or 2 actions. Sensing shares the interval with preprocessing, inference and overhead. Synchronous evaluation waits for observations. Crossing 50 ms in capture-to-action time alone does not establish a missed sensing deadline. The old multimodal p95 was 53.88 ms with 11/127 above one tick. [New timing](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/latency.json) at 128/32 gave median/p95 of 11.54/12.47 ms RGB and 33.86/34.84 ms multimodal, 127 warm observations each, left view and seed 0 only. These figures exclude physics and actuation.

## Phase 0–4 review

### What changed

The [preliminary grid](../kitchen1-push-t-preliminary.md#act-three-training-seeds) used a visible orange and copper T with small start jitter and 30 starts per seed. Physical RGB ACT scored 56/90 (62.2%). The current offset-v4 task varies push direction and offsets, uses two wrist views and tests an ideal backlit target designed to hide the T in RGB. This comparison changes the task, data and optics together. The [raised plastic pilot](implementation-plan.md#evidence-to-preserve) also had low success, so invisibility alone is an incomplete explanation.

The controlled change held the 256 px, 64 spp checkpoints and starts fixed. It changed the evaluation film and sampling together. At 256 px, each policy pixel averaged four noisy camera pixels. At 128 px, each came from a single pixel with half the samples. The tensor shape stayed at 128 × 128. Adjacent RGB differences rose about 2.3 times. Separating resolution from sampling requires further controls.

### Where ACT loses success

I checked 24 archived evaluation and trace pairs covering 3,072 episodes. Each row below uses 128 starts × 2 views × 3 training seeds. Trace seeds matched evaluation order. Final coverage ≥80% agreed with every recorded success flag. Contact means measured force above 0.001 N. Lost means a trial reached the threshold and finished below it.

| Input | Evaluation px/spp | Contact | Reached 80% | Lost | Final success | Final among those reaching 80% |
|---|---|---:|---:|---:|---:|---:|
| RGB | 256/64 | 751 | 100 | 54 | 46 (5.99%) | 46.0% |
| RGB | 128/32 | 740 | 60 | 59 | 1 (0.13%) | 1.7% |
| RGB + polarization | 256/64 | 752 | 233 | 138 | 95 (12.37%) | 40.8% |
| RGB + polarization | 128/32 | 764 | 181 | 147 | 34 (4.43%) | 18.8% |

[Counts](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/retention.json) · [Recount script](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/retention.py) runs from the split128 scratch folder. The denominator of the last column changes by condition. It describes the trajectories and cannot isolate a causal effect on stopping.

Most trials make contact. Many never align, and many lose alignment. For multimodal ACT, 52 fewer trials ever reached the threshold and 9 more lost it, accounting for 61 fewer final successes. Look at lateral correction, overshoot and the eight-action interval between decisions (400 ms at 20 Hz). Keep final success as the primary outcome. A controller that reads simulator coverage would leak privileged information into the policy.

### Review by phase

| Phase | What it established | What deserves another look |
|---|---|---|
| [0, original Stage 0](../12-17-26_experiment.md#stage-0--repository-audit-and-experimental-baseline) | Established the baseline and mapped the path from Isaac physics through wrist sensing, ACT and actions back to physics. The roadmap folds this audit into Phase 1. | Preserve the historical source, assets and checkpoints. Compare scores only within the same task and protocol. |
| [1, audit](phase-1-system-and-parameters.md) | Traced six modalities on both stacks, shared renders, sensor models and backend support. Count grew from 156 to 158 registry entries after depth and RGB variant changes. | Five entries have verified status. Most still need effect tests. The split renderer changed RGB appearance and needs isolated timing. |
| [2, validation](phase-2-baseline-and-validation.md) | Reproduced the paired transfer loss in all 12 cells. Measured latency, checked sensors, compared native RGB and tested the expert. | Original expert scored 114/128 versus the 116/128 gate. Withdrawal scored 128/128 on different starts. Test on a common bank and compare a state-only ACT control. |
| [3, research design](phase-3-research.md) | Selected ACT, paired ablations and random search as baselines. Surveyed policies and tasks. Frontier trial deferred. | The literature search was targeted. The team still needs a minimum acceptable success rate, loss margin and latency deadline. |
| [4, infrastructure](phase-4-experimental-infrastructure.md) | Tested presets, depth readback, replay, cancellation, resume, grouped analysis, Holm correction and power. The 280 replay observations measured image changes and timing. | The pilot supplied no new policy scores. Two frames cannot establish depth convergence. Recompute power with the new paired variance. |


The earlier Phase 4 replay medians were 35.71 ms at 128/32, 27.54 ms at 16 spp, 34.22 ms at depth 4 and 12.37 ms on fast. Recheck fast RGB repeatability and event denoising across seeds. Only use trusted job plans. See the [infrastructure review](phase-5-matched-act.md). Phase 3 forward timings used untrained weights. ACT, Diffusion and SmolVLA took 3.1, 3.9 and 87 ms.

## Historical meeting material through December 17

The December 18 update supersedes the training status and timing interpretation below.

## Team update for reuse

**D09 and D11 follow-up.** [Phase 0–4 review and trajectory recount](phase-0-4-review.md). With frozen multimodal ACT, 233/768 reached 80% coverage at 256/64 and 95 finished there. At 128/32 the counts were 181 and 34. Contact remained frequent. Check both approach accuracy and loss of alignment after contact. Both new training views passed capture audits. Parallel workers share throughput work. Isolated latency tests stay serial.

**December 17 follow-up.** [Phase 5 review and live ACT campaign](phase-5-matched-act.md). D01, D02, D04, D09 and D11 changed. Only physical Stokes now traces polarized spectra. Capture for matched ACT started at 23:17 HST. Success recovery remains unmeasured. The seven slides and earlier charts below describe the historical renderer.

```mermaid
xychart-beta horizontal
    title "Raised plastic replay before and after variant separation"
    x-axis ["Physical before", "Physical split", "Fast before", "Fast split"]
    y-axis "Median ms at 128/32" 0 --> 45
    bar [35.71,39.31,12.37,9.43]
```

The CPU suite overlapped the new replay. Repeat under isolated load before quoting speedups.

- **Faster observations changed behavior.** With ACT weights trained at 256 px and 64 samples per pixel (spp), switching evaluation to 128 px and 32 spp reduced warm median capture-to-action time from 28.08 to 12.22 ms for RGB and 110.67 to 42.18 ms for RGB plus polarization. Multimodal p95 was still 53.88 ms. Eleven of 127 warm observations exceeded 50 ms. Timing used seed 0 and one view. It excludes physics and actuation.
- **Success fell in all 12 comparisons.** RGB went from 46/768 to 1/768 (−5.86 percentage points, 95% interval −8.46 to −3.65). RGB plus polarization went from 95/768 to 34/768 (−7.94 points, −10.94 to −5.08). Coverage fell from 36.21% to 19.18% and 49.18% to 37.69%, respectively. Each arm used two views, three fixed seeds and 128 paired starts. Intervals resample 32 related start groups. [Figure](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/meeting.png) · [Paired analysis](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/effect.txt)
- **Interpretation.** Both settings produce 128 px policy tensors. The original pipeline averaged four noisy pixels per output pixel. At 128/32, neighboring RGB differences increased about 2.3×. Resolution and spp changed together. This demonstrates distribution sensitivity for these checkpoints. The individual effects and performance after matched training remain unknown.
- **Decision.** Future baseline demonstrations, training inputs and evaluations use **128 × 128 px at 32 spp**. Offline ACT reads stored images. Verify the capture manifest, scene and sensor hashes, whole-episode held-out splits and checkpoint provenance before fitting. Use the [control config](../../../configs/experiments/kitchen1-control.yaml) and [default tests](../../../tests/test_config.py). Preserve historical settings for reproduction only. Matched training is queued after capture. Exclude the interrupted pilot. Never substitute an old checkpoint for a matched baseline.
- **Task validity.** The original scripted expert reached 114/128, below 116 required. The tested withdrawal controller achieved 128/128 with mean coverage 88.93% on a different reserved bank. This is an expert feasibility result. It uses simulator coverage, which must stay out of ACT inputs. Reserve 62500–62627 and 62700–62827 from training. Version any new trajectories and repeat shortcut checks. The engineered polarization target passed 256/256 reset views with zero RGB difference, but two of eight pushes had weak polarization. Natural materials remain a separate question.

## Charts for the team update

Rendered versions: [slides (PPTX)](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/visionsim-rl.pptx) · [PDF](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/visionsim-rl.pdf) · PNGs [transfer](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/transfer.png), [latency](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/latency.png), [sensors](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensors.png), [replay](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/replay.png), [inventory](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/inventory.png). Regenerate with `uv run --with python-pptx python build.py` in that folder. The Mermaid charts below render on GitHub and in VS Code with a Mermaid preview extension.

**Frozen ACT success fell when evaluation moved from 256/64 to 128/32** (P2.1, 768 paired outcomes per bar, weights trained at 256/64).

```mermaid
xychart-beta horizontal
    title "Frozen ACT success (%)"
    x-axis ["RGB 256/64", "RGB 128/32", "RGB+pol 256/64", "RGB+pol 128/32"]
    y-axis "Success (%)" 0 --> 14
    bar [5.99, 0.13, 12.37, 4.43]
```

**Capture-to-action time dropped, but the multimodal tail still exceeds 50 ms** (left view, seed 0, 127 warm observations; excludes physics and actuation).

```mermaid
xychart-beta horizontal
    title "Warm capture-to-action (ms)"
    x-axis ["RGB median 256/64", "RGB median 128/32", "RGB+pol median 256/64", "RGB+pol median 128/32", "RGB+pol p95 256/64", "RGB+pol p95 128/32"]
    y-axis "Milliseconds" 0 --> 160
    bar [28.08, 12.22, 110.67, 42.18, 146.06, 53.88]
```

**Physical and fast RGB and stereo cost about the same; polarization is where the stacks differ** (isolated replay at 128/32, median of 100 packets).

```mermaid
xychart-beta horizontal
    title "One sensor at a time, median ms per observation"
    x-axis ["RGB phys", "RGB fast", "Stereo phys", "Stereo fast", "Pol phys", "Pol fast", "iToF phys", "iToF fast", "Events phys", "Events fast", "IMU phys", "IMU fast"]
    y-axis "Milliseconds" 0 --> 25
    bar [12.19, 10.74, 23.45, 20.90, 23.66, 12.27, 15.42, 11.33, 12.64, 11.89, 0.76, 0.08]
```

**Sampling, not path depth, moves replay cost** (P4.6 rerun through the job runner, RGB+polarization, raised plastic T, 280 observations, no policy; depth now applies to every integrator).

```mermaid
xychart-beta horizontal
    title "Replay median ms per observation"
    x-axis ["256/64", "128/32", "Depth 8", "Depth 4", "128/16", "Fast 128/32"]
    y-axis "Milliseconds" 0 --> 170
    bar [158.15, 35.71, 35.39, 34.22, 27.54, 12.37]
```

**Trial counts depend on how often paired episodes disagree** (P4.5 power analysis; starts per seed × view cell for 80% power at ε = 5 pp; the current design has 128). The first two bars use the measured P2.1 spread and the simulated test; the last two are assumed rates for a policy near 50% success. At ε = 2.5 pp the measured cases need 264 and 388 starts. [Table](phase-3-research.md#p32--problem-formulation)

```mermaid
xychart-beta horizontal
    title "Starts per cell needed at a 5 pp margin"
    x-axis ["RGB, P2.1", "RGB+pol, P2.1", "25% disagree (assumed)", "40% disagree (assumed)"]
    y-axis "Starts" 0 --> 400
    bar [80, 100, 228, 364]
```

**Most registered parameters exist in code but await an effect test** (158 entries; path depth became the fifth verified entry on December 17).

```mermaid
xychart-beta horizontal
    title "Registry status"
    x-axis ["Verified", "Implemented, unverified", "Backend only", "Experimental", "Proposed", "Unsupported"]
    y-axis "Entries" 0 --> 120
    bar [5, 109, 10, 9, 20, 5]
```

## Where each meeting answer lives

| Slide | Deliverable and transcript | Milestones | Status and remaining evidence |
|---|---|---|---|
| 1 | Objective and decision rule, 25:34–33:25 | P3.1–2 | Formulation done. Power table quantifies the 2.5 vs 5 pp choice: 128 starts per cell suffice for 5 pp at P2.1 success rates; 2.5 pp needs 264–388. **Team decides ε**, sensor thresholds and latency budget before confirmation. |
| 2 | D01 Rendering, 22:57–33:25 and 54:33 | P1.2, P1.4, P1.6–7 → P4.1–2 | Inventory complete as a census: every entry states its domain. One path-depth control (`sensors.max_depth`) now covers every integrator and is verified by readback and effect. Presets work on the CLI. Effect tests remain for 109 implemented entries. |
| 3 | D02 Sensor parameters and approximations, same discussion | P1.3, P1.5–7 → P2.6, P4.2 | Six paths compared below. Pilot confirmed fast polarization is the largest stack difference. Every sensor setting is now read back from the renderer or listed with a reason ([P4.2](phase-4-experimental-infrastructure.md#what-exists)). [Sensor method audit](sensor-method-audit.md) (December 18, branch `sensor-method-audit`): fast and physical vary render fidelity and sensor model unevenly across modalities. Polarization stacks model different physics. Physical iToF and events are approximations. IMU quantization sits in the wrong stack. A plan is included. All four decisions were taken on December 18, and Phase A is done on the branch: IMU rounding moved to physical with BMI088 values, approximate iToF gets the 1/d² amplitude, S3 dropped, physical iToF mixes returns at edges, `fast` renamed `approximate`. Phases B and C are also done (`81d7960`, `32b6c88`, `779c01c`) and merged into main (`2fb49a5`, December 19; layout 8). They add polarizing plastic, the IMX250MZR camera, adaptive event sub-frames with a log floor at the render's noise floor, dual-frequency traced iToF, sensor-resolution noise with 10 ms exposure blur, and the BMI088 output stage. `make smoke` passed before the merge. Main's layout-5 demos and checkpoints must be collected again. [Sensor fixes report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md). |
| 4 | D03 Optimization, 25:34–33:25 | P3.1–3 → P5.6–7 | [Formulation, method table and literature matrix](phase-3-research.md#p31--related-work-and-research-gap). Proceedings sweep done; the gap holds. Closest evidence (arXiv 2603.22876) uses three fixed presets with no cost. Recommend ablations and random search, then constrained noisy BO. Margin decision pending. |
| 5 | D04 Profiling, 20:47–23:59 and 39:31–40:24 | P2.2–3, P2.8 | Measured. Recheck scaling per workload and isolate instrumentation overhead on identical poses. |
| 5 | D05 Isaac versus Mitsuba, 16:03–20:47 | P2.4 | Five paired poses. Appearance matching remains incomplete. |
| 5 | D06 Training economics, 35:34–40:24 | P2.7–8 | Fixed-budget timing available. Convergence curves and matched 128/32 training cost pending. |
| 6 | D07 Policy survey, 47:51–55:48 | P3.1, P3.4 | [Table, 11 policies](phase-3-research.md#p34--robot-policies). Measured forward: ACT 3.1 ms, Diffusion 3.9 ms, SmolVLA 87 ms. Keep ACT; Diffusion or Consistency Policy as decoder control; SmolVLA or VLA-Adapter as pretrained. Done. |
| 6 | D08 Benchmarks, 44:28–49:03 and 54:33–55:48 | P3.5 | [Table, 12 benchmarks plus datasets](phase-3-research.md#p35--benchmarks-datasets-and-tasks). Isaac Lab Arena checked: 16 tasks, no demonstrations, needs Isaac Sim 6.2. Recommend Isaac Lab Franka stack with a material change, then RoboCasa365. Done. |
| 7 | D09 Baseline validity, 41:49–46:35 | P2.1, P2.5–6 → P5.4–5 | Expert and sensor diagnostics available. Event attribution, state shortcuts, overfitting and corrected policy results remain open. |
| 7 | D10 Pretrained model, 33:25–35:34 and 51:21–55:48 | P3.6 | [Skydive identified](phase-3-research.md#p36--frontier-model-feasibility-d10): macOS GUI control. Astra likely Project Astra (trusted testers only). Trial blocked on macOS and authorization. **Skipped for now by the researcher (December 17).** |
| 4–5 | D11 Experimental matrix | P3.7 → P4.3–6 | [Draft below](#d11--proposed-matrix-draft). Runner, readback and pilot done ([Phase 4](phase-4-experimental-infrastructure.md)). Power analysis done; trial count follows the margin choice. |
| 1–7 | D12 Meeting package | P3.7 | [Seven slides built](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/visionsim-rl.pptx). Survey tables, sweep and power table in Phase 3. Final matrix after the margin decision. |

## D01 and D02 | Highest priority

[Full parameter table, 158 rows](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/inventory/meeting-inventory.csv) · [Backend support](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/inventory/backend_capabilities.csv) · [Source registries](../../../configs/registry/) · [Implementation audit](phase-1-system-and-parameters.md#p13--sensor-implementation-audit)

Regenerate in a new output folder with `uv run python scripts/experiments/registry_tables.py <out>`. Filter by ID and inspect kind, units, range, candidates, default, backend, affected sensors, cost, physical effect, task relevance, source and validation. Backend capability alone does not establish integration. Costs marked possible and relevance marked hypothesis need experiments.

| Meeting category | Table IDs or families | What to check |
|---|---|---|
| Backend | render.backend, render.mitsuba_variant | Mitsuba, Isaac RTX, Cycles, EEVEE and VisionSIM roles |
| Technique | render.integrator.*, render.rasterization, render.hybrid | Path tracing, ray tracing and raster alternatives |
| Sampling | render.spp, render.sampler, render.seed | Variance and time at fixed resolution |
| Transport | render.max_depth.*, render.rr_depth, render.indirect_illumination | Bounces and global illumination |
| Lighting | light.*, render.direct_only, material.specular_ior | Shadows, reflections and highlights can be coupled to transport. Verify independent switches. |
| Materials | material.*, render.polarized_transport | BSDF, roughness, refractive index, polarization |
| Image generation | render.film_px, render.denoise.*, rgb.exposure_* | Film versus policy input, filtering and exposure |
| Imperfections | rgb.*, camera.*, imu.* | Shot and read noise, distortion, quantization and drift |
| Modality physics | stereo.*, polarization.*, itof.*, events.* | Geometry, analyzers, multipath and thresholds |
| Timing | time.*, imu.rate, events.subframes, rgb.exposure_time | Integration, sampling, observation cadence and age |

The snapshot covers 69 rendering and 89 sensor entries. It includes 54 continuous, 19 integer, 42 categorical, 41 binary and two ordinal entries. **Five verified, 109 implemented but unverified, 10 backend-supported, nine experimental, 20 proposed and five unsupported.** **Gap closure, December 17.** The regenerated [meeting inventory](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/inventory/meeting-inventory.csv) no longer has unspecified cells. It classifies each previous gap as one of: fixed in this build (51), Boolean (41), proposed with no project domain (13), or an explicit scene-defined or derived domain. Missing costs and relevance are labeled hypotheses, never measurements. `tests/test_fidelity_replay.py::test_domains` keeps it that way. Verify actual effective values, measure marginal cost and test sensor consequences before promotion. Only film size, spp and stack are currently search factors. Near clip is verified separately. Exhaustiveness remains open.

### Six modalities at 128/32

[Isolated sensor replay](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/sensor-times.csv), median milliseconds per observation, 20 warmups and 100 measured packets on one raised-plastic trajectory. These timings include encoding. Shared passes make sums misleading.

| Sensor | Fast model | Physical model and limitations | Fast / physical ms |
|---|---|---|---|
| RGB | Clean path-traced film with auxiliary normals | Same transport plus exposure, shot/read noise, saturation and 10-bit digitization. No default motion blur or Bayer pipeline. | 10.74 / 12.19 |
| Stereo | Two path-traced eyes, 18 mm baseline | Same views plus independent camera noise. Outputs are images. Matching and calibration errors require separate tests. | 20.90 / 23.45 |
| Polarization | Diffuse Fresnel estimate from normals, index 1.5, S3 zero | Spectral Stokes transport with material and specular effects. Analyzer noise is optional. | 12.27 / 23.66 |
| iToF | Ideal wrapped phase from geometric distance | Direct taps from distance, albedo and incidence with falloff, ambient, noise, saturation and phase decoding. Indirect return is optional and approximate. | 11.33 / 15.42 |
| Events | Ideal change in log intensity from last event | v2e threshold variation, filtering, leak and shot noise. One intensity frame per snapshot by default misses intervening motion. | 11.89 / 12.64 |
| IMU | Last three poses, quantization step 0.05 | 25 poses at 500 Hz with white noise and bias walk. Mounting errors and drift remain uncalibrated. | 0.08 / 0.76 |

RGB and stereo pay for the same number of path-traced views in both modes. Noise processing and auxiliary outputs explain why the modes can differ modestly. This comparison cannot establish the benefit of replacing path tracing with rasterization.

## D04–D06 and D09 | Technical answers

- **Profile.** The old six-sensor chart grouped unassigned work with resize. Physical 128/32 replay took 79.05 ms median. Mean scene update was 25.92 ms for transforms and parameter commits, versus 0.70 ms packing. NumPy conversion includes waiting. Camera jobs are serial within the measured pair. Live streaming may overlap action execution. Device-wide GPU utilization averaged 51.7% and peak device memory was 794 MiB on repetition zero. CPU RSS and threads are process metrics. RGB plus polarization throughput was 28.32, 34.88 and 36.50 observations/s for one, two and three workers. Prefer two for this replay.
- **Native RGB.** [Side by side](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/native.png). Isaac RTX RaytracedLighting took 3.33–3.38 ms versus Mitsuba 9.93–12.52 ms (roughly 296–300 versus 80–101 frames/s by reciprocal median). Five frozen poses matched wrist geometry and resolution. Lighting, materials, display processing, auxiliary buffers and caching limit comparison.
- **Cost.** Physics 500 Hz → 25 ticks per 50 ms action → 20 Hz control → eight actions per 400 ms replan → 2.5 Hz. A 390 ms sensing allowance assumes 10 ms for everything else. Per view, 52 × 125 = 6,500 unique training frames. At 20 complete observations/s rendering alone would take 325 s. Offline ACT reused frames for 12,500 × 8 = 100,000 examples. Historical median fit times were 345.8 s RGB and 397.7 s multimodal. Report collection wall time, render share, fit and inference separately. [Calculator](../../../scripts/experiments/training_cost.py) and [timing details](phase-2-baseline-and-validation.md).
- **Validity.** Goal pose still predicts direction. Preserve offset quartets and test state-only ACT, held-out learning curves and sensor removal. At 2.5 Hz event counts correlated 0.542 with RGB change versus 0.057 with a shifted window. Compare frame differences, shuffled and zero events before attributing gains. Stereo naive depth was off by 49.9 mm at 0.2 m in one oblique projection. Validate rectification on images. Report circular and ordinary iToF errors. RGB response and IMU tests check assumed simulation behavior. Real calibration remains deferred.

## D03, D07, D08 and D10 | Phase 3 discussion and open work

Choose minimum cost given scene, task, sensors, hardware and robot policy. Require the paired lower success bound to clear a prespecified loss margin and enforce per-sensor quality and p95 latency constraints. Discuss 2.5 versus 5 percentage points before trials. Keep the configuration selector separate from ACT.

| Candidate proposal | When to use it | Main check |
|---|---|---|
| Grid and random search | Small verified space and equal-budget baselines | Coverage of interactions and repeatability |
| Multi-objective Bayesian optimization | Expensive trials with uncertain performance and cost | Compare feasible Pareto coverage per GPU-hour |
| NSGA-II | Mixed discrete choices and broad trade-offs | Population evaluation expense |
| Learned surrogates | Predict runtime and success from logged trials | Calibration on unseen configurations and scenes |
| Contextual bandits | One selection per task context | Exploration cost and coverage of contexts |
| Reinforcement learning | Sequential choices that affect future observations | Demonstrate value beyond static selection and account for switching time |

Primary sources, the proceedings sweep, the gap statement and the full method table are in [Phase 3](phase-3-research.md). Closest formulation: Learning to Simulate (ICLR 2019) and Meta-Sim (ICCV 2019) search simulator parameters for downstream accuracy but ignore compute and sensor physics. Closest evidence: an arXiv 2026 VLA study (2603.22876) finds real success rises with render fidelity but gains are "marginal beyond" 4 spp at depth 4; it moves spp, depth and denoising together and reports no cost. PolaRiS (RSS 2026) and RobotArena∞ 360 study evaluation fidelity, and EVIS and GS-Playground report cost at fixed settings. None optimizes settings against compute under a success constraint. Start with paired ablations and random search. Move to constrained noisy multi-objective BO (BoTorch qNEHVI) once five or more factors pass P4.2. Add a contextual bandit when there are at least two contexts. These are proposals.

- P3.2 — Power analysis from P2.1 quartets: σ = 7.0 pp (RGB) and 8.6 pp (RGB+pol). For 80% power at true difference 0, ε = 5 pp needs 80–100 starts per seed × view cell and ε = 2.5 pp needs 264–388 (simulated bootstrap test). Assumed disagreement of 25–40% for a stronger policy raises ε = 5 pp to 228–364 starts.
- P3.4 — measured forward medians on the RTX 5080: ACT 3.1 ms, Diffusion 3.9 ms, SmolVLA 87 ms. [Policy table](phase-3-research.md#p34--robot-policies): ACT, Diffusion, Consistency Policy, SmolVLA, VLA-Adapter, Octo, TinyVLA, OpenVLA/OFT, π0/π0.5, GR00T N1.6 (weights non-commercial) and DreamZero (14B world action model). π0.5 inference needs >8 GB, LoRA >22.5 GB per openpi.
- P3.5 — [benchmark table and task-to-sensor hypotheses](phase-3-research.md#p35--benchmarks-datasets-and-tasks). Only Isaac Lab, Isaac Lab Arena and BEHAVIOR-1K run on Isaac Sim. RLBench and MimicGen carry restrictive licenses.
- P3.6 — Skipped for now by the researcher. Skydive is a macOS GUI agent and this host runs Linux. Project Astra is not public. Gemini Robotics-ER 1.5 is an API alternative but would send research images externally. Needs authorization and confirmation of the intended model from George.

## D11 | Proposed matrix (draft)

| Item | Proposal | Status |
|---|---|---|
| Vary first | spp {16, 32, 64}, film {128, 256} at fixed policy-tensor size, stack {physical, fast}, then path depth {4, 8} (now verified). Denoising after its P4.2 check. | Replay pilot measured cost and image change. Depth 8 ≈ unbounded, so drop it as a cost lever. |
| Freeze | Kitchen1 Push-T, raised plastic T for replay and coded retarder for ACT, Franka, wrist views, starts 70000–70127, ACT config, 20 Hz control, eight actions per replan | — |
| Policy | ACT only; frozen weights for sensitivity (P5.4), matched 128/32 training only after approval (P5.5) | Matched campaign underway |
| Sensors | RGB and RGB + polarization; others measurement-only until their validation passes | — |
| Metrics | Paired success (primary), coverage, position mm, yaw deg, failure types, capture-to-action p95, per-modality error vs P5.1 reference | — |
| Trials | ε = 5 pp: 128 starts × 2 views × 3 seeds = 768 paired outcomes per arm covers the measured P2.1 spread (simulated power 0.94). ε = 2.5 pp: 400 starts (2,400 per arm). Recompute from the first matched-baseline outcomes, which will likely disagree more often. Holm within each preregistered family. | Power done; margin pending |
| Runner | [fidelity_jobs.py](../../../scripts/experiments/fidelity_jobs.py): evaluate jobs gated on checkpoint hash and provenance; frozen RQ1 checkpoints run from the cfbd179 worktree | Tested on GPU |
| Compute (estimate) | At up to 125 control steps per episode and 2.5 Hz, ~16 observations per episode → ~12,300 observations per arm. At the measured 35.7 ms replay median that is ~7 min of render time per arm at 128/32 and ~32 min at 256/64, excluding physics, inference and startup. | Estimate, not measured end to end |

## D11 and D12 | Later steps

1. P3.7 and P4.1–6. Done for the measurement-only scope ([Phase 3](phase-3-research.md), [Phase 4](phase-4-experimental-infrastructure.md)). Remaining before confirmation: the team's margin choice, then freeze the matrix and trial count.
2. P5.1–3. Establish a converged high-spp reference. Reduce spp, bounces, indirect light, materials and sensor effects, then compare approximate and minimal rasterization only where supported. Isolate each change before combinations.
3. P5.4–5. Keep frozen sensitivity distinct from matched training. For the new baseline use fresh ACT at 128/32 with the same approved expert bank, held-out episodes, RGB and RGB plus polarization, paired starts and seeds 0–2. Compare each stack on its own distribution at matched sampling first. Report cross-stack transfer separately. See the matched run above.
4. P5.6–9. Plot success, measurement quality, latency, throughput, GPU use and training cost with uncertainty. Compare selectors under equal budgets. Start in Kitchen1. Test new objects or tasks and then held-out rooms when justified. Measure delay and missed deadlines.
5. P5.10. Close unresolved items or state which claims remain blocked. Keep the final evidence and decision history linked here.
