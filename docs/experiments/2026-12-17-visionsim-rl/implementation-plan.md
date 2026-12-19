# VisionSim-RL — Phased research and implementation roadmap

[December 17 meeting answers and open items](meeting-answers.md)

**Created and last reviewed** December 17, 2026 HST  
**Status** Phases 1–2 reviewed. Phase 3 complete in [phase-3-research.md](phase-3-research.md) except P3.6, which is skipped by request. Phase 4 exit gate met for the measurement-only scope in [phase-4-experimental-infrastructure.md](phase-4-experimental-infrastructure.md). Next: ε decision, then P5.1 and P5.4. See [current handoff](progress.md) before using the historical snapshot below.  
**Research objective** RSS 2027 and subsequent research publication  
**Authoritative specification** [December 17 experiment plan](../12-17-26_experiment.md)

This roadmap adds milestones, decisions, validation gates and handoff instructions to the original 14 stages. Retain the original document and its full parameter lists, survey requirements and reporting instructions. This file contains the complete execution checklist. Saving the plan does not launch experiments.

## Agent handoff

### Start here

1. Read the repository AGENTS.md, [README](../../../README.md), [setup guide](../../setup.md), the original specification and this plan. Review the storage rules under /mnt/hologram and /mnt/scratch. Check the latest instructions from the researcher before executing a phase.
2. Run the read-only checks below. Record changes since this snapshot before touching code. Preserve user edits, generated data and provenance-bound worktrees. Both this file and the original specification were untracked at handoff. A fresh checkout may lack them. Use the shared workspace or copy both together.
3. Read the latest progress record and update [meeting answers](meeting-answers.md) after each relevant test, implementation or decision. The original snapshot below predates P2.1 recovery. P3 is the next meeting preparation work.
4. Defer training until a research comparison needs it. Keep both interrupted queues stopped. For future ACT baselines use 128 px at 32 spp throughout capture, training data and evaluation. Historical checkpoints are archival controls only.
5. Record each task ID, status, evidence, blockers and next action. At a handoff, record active units, PIDs, commands, log paths and last verified job counts with an HST timestamp. Recheck live state each time.

~~~bash
git status --short --branch
git worktree list
git branch -vv
systemctl --user list-units 'k17-*' --all
nvidia-smi
~~~

### Workspace snapshot

Worktrees are siblings under /home/cmoore. Commit IDs are the December 17 snapshot.

| Worktree | Branch and commit | What to preserve |
|---|---|---|
| sensor_sim | main 357eddc | User edits to profiling, configs, docs, replay and tests, plus untracked research files. Generic film default 512 px. |
| sensor_sim-rq1-phase1 | rq1-phase1 0953e92 | Historical ACT and sensor provenance. Keep available for reproduction. |
| sensor_sim-kitchen17 | kitchen17 9a923b3 | Completed Kitchen1 reference, trajectory bank and wrist replay implementation. |
| sensor_sim-default128 | default128 cfbd179 | 128 px / 32 spp default, target rendering overrides and capture-to-action timing. |
| sensor_sim-wrist17 | wrist17 0f51c66 | Optional sensor paths including stereo rectification, event subframes and indirect iToF. Validate before adoption. |
| sensor_sim-layout5-run and /tmp/sensor_sim-team-report | detached e60cca9 | Historical worktrees. Check ownership and use before changes. |

### Evidence and recovery paths

~~~bash
O=/mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216
X=$O/control17
Y=$O/default128
H=/mnt/hologram/projects/sensor-sim/results/push-t-kitchen1-rq1-act/experiment/plans/2026-12-17-control
cat "$H/summary.md" "$H/render-128/status.md"
tail -20 "$X/driver.log" "$Y/driver.log"
~~~

- [Reference summary](/mnt/hologram/projects/sensor-sim/results/push-t-kitchen1-rq1-act/experiment/plans/2026-12-17-control/summary.md) and [methods](/mnt/hologram/projects/sensor-sim/results/push-t-kitchen1-rq1-act/experiment/plans/2026-12-17-control/readme.md). H also contains results.json, rq2-results.json, registered.json, bank.json, videos/ and evidence/.
- [Render validation](/mnt/hologram/projects/sensor-sim/results/push-t-kitchen1-rq1-act/experiment/plans/2026-12-17-control/render-128/readme.md) and [last recorded status](/mnt/hologram/projects/sensor-sim/results/push-t-kitchen1-rq1-act/experiment/plans/2026-12-17-control/render-128/status.md). Review screen.jsonl, motion.jsonl and wrist-rotation.png.
- X contains the reference registration, bank/, runs/, rq2/ and analysis scripts. Y contains the validation driver, frozen.py, latency/, frozen/, runs/, driver.log and fresh-canceled.txt. Inspect environment scripts before sourcing. Preserve the original artifacts.
- Reference completed 48/48 jobs and controlled RQ2 completed 18/18. Six rerendered archives matched the original trajectory hashes. Timing completed 0/4 with 12 failed attempts. Frozen completed 0/12 with 36 failed attempts. The validation driver was stopped at cancellation. See P2.1 for the broken links.
- The historical RQ1 target used a simulated polarization-coded retarder and backlight with a separate collision body. This does not establish passive invisibility of a raised plastic object. Historical RQ2 used raised plastic, left view, 32 paired starts per seed. Keep these contexts separate.

## 1. Document organization and preservation

Use stable filenames and task IDs. Retain this consolidated file as the handoff until separate phase documents are created. If split, link each task to one authoritative checklist and keep this file as the index. Proposed companion files in this directory are README.md, progress.md, decisions.md, risks-and-blockers.md, meeting-deliverables.md and the following phase files.

| Phase | Proposed file | Original stages | Priority |
|---|---|---|---|
| 1 | phase-1-system-and-parameters.md | 0–2 | P0 |
| 2 | phase-2-baseline-and-validation.md | 3–6 | P0 |
| 3 | [phase-3-research.md](phase-3-research.md) | 7–10 | P0/P1 |
| 4 | [phase-4-experimental-infrastructure.md](phase-4-experimental-infrastructure.md) | 11 and pilot 12 | P1 |
| 5 | phase-5-systematic-experiments.md | 12–13 | P1/P2 |

Each phase record should include creation and update dates, branch, commit, dependencies, numbered tasks, implementation instructions, artifacts, validation commands and acceptance checks. Use Planned, In progress, Validation pending, Verified, Blocked, Deferred or Experimental. A checked task requires linked evidence. Mark estimates and approximations explicitly.

## 2. Research direction and inherited decisions

### Research questions

| Paper question | Investigation | Original questions |
|---|---|---|
| RQ1 — Fidelity | Which physical effects influence robot performance under which conditions? | 1 |
| RQ2 — Efficiency | How do fidelity, compute and downstream performance trade off? | 2, 5 |
| RQ3 — Automatic configuration | Can a selector preserve performance at lower cost across contexts? | 3, 4 |

Evaluate generalization across all three. Keep the configuration selector separate from the robot controller. In historical reports RQ1 means modality advantage and RQ2 means fast versus physical. The primary implementation comparison trains and evaluates each policy on the same stack at matched sampling. Cross-stack transfer is a separate question.

### Initial settings

| Component | Decision |
|---|---|
| Environment and task | Kitchen1 Push-T, Franka Panda, balanced offset-v4 reference starts |
| Policy | Corrected ACT only, ImageNet pretrained encoders |
| Training | Batch 8, 12,500 updates, seeds 0, 1, 2 |
| Rendering | Default for new demonstrations, training and matched evaluation is 128 × 128 at 32 spp. Preserve historical 256 × 256 at 64 spp. Pin both explicitly. |
| Control | 20 Hz, eight executed actions per replan |
| Inputs | RGB baseline versus RGB plus polarization. Keep RGB present. |
| Auxiliary dropout | 0.0 primary, 0.3 robustness, intact and missing polarization |
| Reference data | 52 shared training trajectories, 8 probe validation and 20 probe test trajectories. Preserve whole-episode splits. |
| Initial evaluation | 128 paired starts per seed and view, two views, grouped by related quartets |
| Deferred | Other policy training, complex encoders, broad sweeps, three-room campaigns, heterogeneous training, hardware validation |
| Canceled | New training solely to compare render resolution and sampling cost |

### Evidence to preserve

| Historical measure | Result | Interpretation |
|---|---:|---|
| RGB success | 5.99% | Controlled baseline |
| RGB plus polarization success | 12.37% | Promising modality advantage |
| Paired difference | +6.38 pp, 95% interval [+3.39, +9.11] | Positive for all seeds |
| Dropout effect with intact sensors | −5.86 pp | Keep optional |
| Dropout effect in full outage | +5.86 pp | Robustness benefit |
| Expert success | 114/128 | Below required 116/128 |
| 128/32 optical acceptance | 256/256 | All reset views passed. Two of eight push views were weak. |
| Preliminary sensor timing | 26.61 ms at 128/32, 68.48 ms at 256/64 | Development benchmark only. End-to-end checks outstanding. |
| Physical 32 spp success | 11.46% | Raised plastic |
| Fast 32 spp success | 9.38% | Matched sampling |
| Fast 1 spp success | 7.29% | Sampling comparison |

The physical32 minus fast32 paired interval was [−4.17, +9.38] pp. The implementation advantage remains uncertain. Treat the policy findings as exploratory because the expert missed qualification. The prior intervals resampled paired start groups while holding training seeds fixed.

## 3. Milestones and dependencies

~~~mermaid
flowchart TD
    A[1 Audit and registries] --> B[2 Baselines and validation]
    A --> C[3 Research and optimization proposal]
    A --> E[4 Experiment runner]
    B --> D[Meeting package]
    C --> D
    B --> F[Small pilot]
    E --> F
    C --> F
    F --> G[5 Systematic experiments]
    G --> H[Publication package]
~~~

Start literature work alongside the audit. Infrastructure depends on stable registry interfaces. Large campaigns require a validated baseline, frozen matrix, documented budget and a separate decision to launch. Before substantial implementation publish the planning report required by Section 9 covering repository state, reuse, gaps, confirmed problems, architecture, dependencies, cost estimates, immediate experiments and risks.

## Phase 1 — System audit and parameter inventory

**Stages 0–2 · P0 · D01 and D02.** Produce the verified inventory for the next research meeting.

### P1.1 — Establish the development baseline

- [ ] Record local branches, worktrees, commits, pending changes, GPU processes and scheduled work.
- [ ] Compare main, kitchen17, default128, wrist17 and rq1-phase1 for ACT, sensors, profiling, evaluation and scene provenance. Record which changes depend on others.
- [ ] Preserve user edits and historical worktrees. Use an isolated integration branch and integrate compatible changes individually after testing.
- [ ] Reconcile the 128/32 development default with main. Pin historical configs and verify their resolved settings before and after integration.
- [ ] Record OS, CPU, GPU count and memory, drivers, CUDA, Python environments, Isaac Sim/Lab, Mitsuba, Dr.Jit, Blender, VisionSIM, scene, robot, policy and seeds.
- [ ] Publish state report, branch comparison, reproducible environment manifest, baseline config and issue register. Confirm reproduction or document exact blockers.

### P1.2 — Trace the complete pipeline

- [ ] Trace scene configuration → Isaac physics → robot/object/camera synchronization → rendering → shared buffers → sensor models → normalization → encoders/history → ACT → actions → physics.
- [ ] Trace collection, training, evaluation, replay and profiling separately. Include scene generation and conversion when used.
- [ ] For each transition record callable, input/output types, frame, shape, dtype, units, device, timing, synchronization, copies, serialization, shared dependencies and tests.
- [ ] Publish a diagram and trace one observation end to end with source references.

### P1.3 — Audit both implementations of all six sensors

| Modality | Inspect |
|---|---|
| RGB | Rendering, exposure, response, noise, clipping, normalization |
| Stereo | Two viewpoints, baseline, calibration, rectification, disparity |
| Polarization | Polarized transport, Stokes conventions, analyzer response and noise |
| iToF | Modulation, phase, amplitude, depth, wrapping and multipath |
| Events | Sampling, subframes, thresholds, state, accumulation |
| IMU | Pose derivatives, gravity, bias, noise, integration, timestamps |

- [ ] Trace all twelve fast and physical combinations. Identify actual VisionSIM calls, independent passes, shared buffers, geometric approximations and postprocessing.
- [ ] Explain comparable RGB and stereo costs through shared operations. Separate measured and expected costs.
- [ ] Record branch-only options, missing physical effects, output changes, source references and validation status using the Stage 0.3 comparison columns.

### P1.4 — Build the rendering registry

- [ ] Inventory every Stage 1 parameter across rendering methods, light transport, sampling, resolution, materials, geometry, lighting, camera optics, postprocessing and execution.
- [ ] Retain every Stage 1.7 field including ID, meaning, type, units, default, range, candidate values, backend, source, runtime mutability, rebuild requirements, dependencies, incompatible settings, affected sensors, expected cost, physical effect, relevance, tests and references.
- [ ] Add implementation version, config path, effective value, evidence location, verification date and whether the change affects scene semantics, measurement or execution.
- [ ] Classify each as verified, implemented but unverified, backend-supported pending integration, experimental approximation, proposed, unsupported or unknown. Only verified controls enter automated searches.

### P1.5 — Build the sensor registry

- [ ] Cover all Stage 2 fields for RGB gain/exposure/noise/blur, stereo baseline/focal length/disparity/matching, polarization analyzer angles/extinction/Stokes, iToF frequency/phase/integration/multipath, event thresholds/refractory period/subframes and IMU bias/random walk/noise density.
- [ ] Treat temporal sampling, synchronization, accumulation windows and latency explicitly. Encode dependencies such as event subframes increasing rendering passes.
- [ ] Validate registry types, units, unique IDs, reference integrity and consistency with resolved defaults.

### P1.6 — Construct the backend capability matrix

- [ ] Inspect Mitsuba 3, Isaac native, Blender Cycles, EEVEE and VisionSIM rendering dependencies using official documentation, installed versions and minimal tests.
- [ ] Separate backend capabilities from repository integration. Record unsupported combinations and unresolved access limitations.

### P1.7 — Select a tractable initial search space

| Factor | Candidates subject to verification |
|---|---|
| Film size | 128, 256, 512 px |
| Sampling | 1, 4, 16, 32, 64, 256 spp. Up to 1024 for convergence if justified. |
| Maximum path depth | 1, 2, 4, 8, 16 under verified backend semantics |
| Denoising | On and off |
| Backend | Mitsuba and Isaac native RGB |
| Sensors | Fast and physical |
| Noise | Disabled, calibrated or explicitly assumed |
| Observation frequency | 5, 10, 20 Hz |
| Communication | Existing file and memory paths |

- [ ] Publish comprehensive tables and a separate verified search subset. Retain unsupported candidates in the inventory.

**Exit gate** All six sensors, twelve implementation paths and five backend families are documented. Registries validate, active parameters trace to real code, the architecture is reproducible and historical configs are preserved. Link inventory tables and unresolved gaps to the meeting package.

## Phase 2 — Trustworthy baselines, profiling and validation

**Stages 3–6 · P0 · D04, D05, D06 and D09.** Establish trustworthy compute, measurement and task baselines.

### P2.1 — Recover frozen evaluation without training

The prior error was missing_scene_provenance. Three inspected checkpoint links under Y/latency and Y/frozen point to control17/<cell>/checkpoints, omitting runs/. The corresponding original left RGB seed 0 metrics contain provenance. This is a confirmed path defect. Recheck all other dependencies after correcting it.

- [ ] In a new validation directory inspect Y/frozen.py. Keep X/registered.json as the registration. Resolve relative cell, output and checkpoint paths against X/runs. Verify a real file exists at each resolved destination. A matching link string alone is insufficient.
- [ ] Verify all checkpoint weights, final/metrics.json, source scene, sensor layout, hashes and reference evaluation records before scheduling. Preserve originals. Recreate only the validation links in the isolated directory.
- [ ] Use the original pinned 256/64 config and explicit eval.target_film_px=128 and eval.target_spp=32 overrides. Keep source and target provenance distinct. Reject missing metadata, unintended changes and incompatible tensors.
- [ ] Run one-episode smoke checks for RGB and RGB plus polarization with separate outputs. Stop on deterministic errors.
- [ ] Run four isolated timing jobs for left seed 0, two inputs × two render settings, eight identical starts per job. Alternate configuration order between inputs.
- [ ] Run twelve frozen jobs at 128/32 for two inputs × two views × three seeds, without dropout, paired to the original 256/64 records. Check exact start equality for seeds 70000–70127.
- [ ] Publish per-seed timing, success, coverage, position and yaw deltas, plus failure diagnostics. Verify all 16 jobs, no training commands and unchanged checkpoint hashes. Do not weaken provenance checks.

### P2.2 — Correct profiling and synchronization

- [ ] Reuse [existing profiling](../../profiling.md). Trace scene update and resize before optimizing. Separate physics, extraction, transforms, acceleration structures, initialization, compilation, rendering, sensor emulation, denoising, resize, transfers, serialization, normalization, inference and action conversion.
- [ ] Record complete wall time and stage spans. Synchronize GPU measurements where needed. Compare instrumented and minimally instrumented runs. Explain overlapping spans and shared work.
- [ ] Separate cold start, warm-up, steady state, sustained throughput and concurrent throughput. Capture-to-action begins at synchronous observation request and ends when the CPU action chunk is available. Report physics and actuation separately.

### P2.3 — Profile supported configurations

- [ ] Test RGB, each extra modality alone, RGB plus each modality and all six together across fast/physical, file/memory and 128/32 versus 256/64. Document equivalent or unsupported cases. Record implicit dependencies.
- [ ] Use an exclusive workstation, 20 warm-ups, 100 measured observations per screen and three repetitions for finalists. Require at least 1,000 measured observations for p99 interpretation. Keep P2.1 short timing checks separate.
- [ ] Report sample counts, mean, median, p95, standard deviation, throughput, peak memory, CPU/GPU utilization, deadline misses and GPU sharing. Label any untrained profiling fallback and exclude it from policy results.
- [ ] Compare the 2 ms physics tick, 50 ms action period, 50 ms observation-plus-inference target for 20 Hz updates and 400 ms eight-action window separately. Distinguish simulated and wall time.

### P2.4 — Match Isaac native and Mitsuba RGB

- [ ] Freeze identical states. Match resolution, FOV, intrinsics, extrinsics, pose, materials, lighting, exposure and frame synchronization where supported.
- [ ] Check projected calibration points. Target at most one output pixel reprojection error before interpreting image differences. Document unavoidable differences.
- [ ] Capture reset, approach, contact, push and near-goal views. Measure initialization, rendering, observation cost and repeated-render variance.
- [ ] Publish paired images, differences, PSNR and SSIM with common color processing. Neither backend provides independent physical ground truth.

### P2.5 — Qualify task and expert

- [ ] Audit the 114/128 outcome by direction, approach, off-line pushes, contact loss, overshoot, collision and reachability.
- [ ] Verify complete T and goal footprints, arm reach and joint limits, balanced directions, diverse actions, contact, success and termination. Check for leakage from gripper starts, robot state or goal coordinates.
- [ ] Repeat fixed-action, state-only and goal-only controls. Compare trajectory diversity and success by direction.
- [ ] Repair reproducible failures using development starts. Use a separate held-out bank to qualify at least 116/128 successes. Freeze that bank before use.
- [ ] Keep historical trajectories intact. Require a separate collection decision if task or expert changes invalidate the bank. Keep downstream claims exploratory while qualification fails.

### P2.6 — Validate each sensor

| Sensor | Test | Evidence |
|---|---|---|
| RGB | Uniform intensity, exposure, noise, clipping | Response and noise curves |
| Stereo | Known-depth planes, independent views, occlusions | Disparity endpoint error, bad pixels and depth error |
| Polarization | Analyzer rotations, controlled materials and camera rotation | Stokes, DoLP, wrapped AoLP error and valid coverage |
| iToF | Known depths, wrapping boundaries and reflective surfaces | Depth MAE/RMSE, circular phase, amplitude and invalid returns |
| Events | Static scene, moving edge, intensity changes | Counts, polarity, temporal alignment and correspondence |
| IMU | Stationary, constant velocity, known acceleration and rotation | Gravity convention, bias, drift, RMSE and timestamps |

- [ ] Repeat all 256 paired optical reset views for any changed optical pipeline. Require maximum absolute RGB difference ≤ 1e-6 and at least 20 pixels where the norm of the change in (S1/S0, S2/S0) exceeds 0.3.
- [ ] Measure reset, approach, contact, push and finish separately. Inspect individual T surfaces and gripper occlusion, especially the two previously weak pushes. Report worst cases alongside medians.
- [ ] Validate wrist-angle compensation and Stokes sign conventions on known rotations before changing ACT inputs. Preserve raw measurements and fixed display scales.
- [ ] Audit event sampling frequency, temporal windows, thresholds, leakage, capacity and future-frame access. Compare RGB, previous frames, frame differences, true events, shuffled events and zeroed events. Start with measurement and dataset diagnostics. Reserve new policy fits for P5.5.
- [ ] Define tolerances from analytic scenes or documented references before tests. Label assumed noise, approximations and unverified effects.

### P2.7 — Develop the cost calculator

- [ ] Implement the Stage 6 calculator. For one camera stream use observations = episodes × duration in seconds × observation Hz. Account for cameras, environments, passes, subframes, reuse, caching and shared renders without double counting.
- [ ] Estimate collection seconds from observations divided by measured aggregate observation throughput. Estimate training seconds from updates × batch size divided by measured examples/s. Include initialization, evaluation, inference, scheduling overhead and overlap.
- [ ] Report unique observations, rendering, collection, training, evaluation, wall time, GPU-hours, storage, real-time factor and misses when measurable. Separate offline throughput from online deadlines.
- [ ] Evaluate 1, 2, 2.5, 5, 10, 20, 30, 50 and 100 Hz scenarios. Label assumptions. Validate against one historical campaign and one pilot. Report prediction error and revise above 15%.

### P2.8 — Benchmark concurrency

- [ ] Test one, two and increasing concurrent jobs while monitoring memory, CPU, GPU, failures and completed work/hour. Include rendering, evaluation, existing short training benchmarks and mixed workloads where appropriate. Never use the canceled campaign.
- [ ] Stop increasing at instability, resource pressure or diminishing throughput. Select the lowest concurrency within 95% of best stable aggregate throughput. Keep isolated latency profiling separate.

**Exit gate** Link recovered evaluations or exact blockers, profiling overhead and shared costs, matched backend comparisons, expert qualification, all sensor reports, validated cost model and scheduling recommendation. An unresolved blocker prevents dependent claims.

## Phase 3 — Research, optimization, policies and benchmarks

**Stages 7–10 · P0 for investigation, P2 for costly implementation · D03, D07, D08, D10, D11 and D12.** Run independent research alongside Phases 1 and 2.

### P3.1 — Conduct a structured literature review

- [ ] Search primary papers, proceedings, official implementations and benchmark documentation for simulation fidelity, computational imaging, physical sensors, domain randomization, multi-fidelity and Bayesian optimization, simulator configuration, sensor ablation, transfer, adaptive rendering and cost-aware learning.
- [ ] Record date, source link, research question, method, setting, evidence, limitations, code availability and applicability. Separate demonstrated results from research proposals.
- [ ] Produce a related-work matrix and explicit gaps that VisionSim-RL can address.

### P3.2 — Formalize the optimization problem

- [ ] Define configuration x, context c (scene, task, sensors, policy and hardware), performance P, cost C, modality fidelity F and latency L.
- [ ] Minimize C(x,c) subject to P(x,c) ≥ P_reference(c) − ε, L95(x,c) ≤ budget and each F_m(x,c) ≥ F_min,m. Reverse the fidelity inequality for error metrics. Also report nondominated configurations.
- [ ] Compare candidate noninferiority margins of 2.5 and 5 percentage points against historical paired outcomes and acceptable task degradation. Freeze the margin before confirmation. Require the lower confidence bound to clear the negative margin. Report insufficient evidence as inconclusive.

### P3.3 — Compare optimization methods

- [ ] Include grid search, NSGA-II and contextual bandits explicitly. Compare the selector against equal-budget baselines.
- [ ] Compare manual selection, individual ablations, random search, Sobol sampling, Bayesian and multi-objective optimization, successive halving, surrogate models, context-conditioned selection and dynamic reinforcement learning.
- [ ] Assess mixed parameters, constraints, noisy success, sample cost, feasibility and interpretability. Begin with ablations and space-filling samples, compare random search, then consider constrained Bayesian optimization and context prediction.
- [ ] Require measurable improvement under equal budgets before adopting a more complex selector. Document the recommended first method and the path to a learned selector.

### P3.4 — Survey robot policies

- [ ] Review recent RSS and CoRL proceedings, efficient SmolVLA alternatives, VLAs and world action models. Use the D07 columns in meeting-answers.md.
- [ ] Investigate ACT, Diffusion, SmolVLA, relevant OpenPI releases and all Stage 8 candidates. Verify public weights, licensing, inputs, integration effort, actions, history, data, memory, training and inference cost.
- [ ] Rank Push-T suitability using attributed estimates or measured results. Keep initial experiments ACT-only.

### P3.5 — Survey benchmarks, datasets and tasks

- [ ] Record Isaac compatibility, material controls, asset access and expert demonstration availability for each entry in D08.
- [ ] Cover the Stage 9 list and Push-T, RoboMimic, ManiSkill, RLBench, LIBERO, RoboCasa, BEHAVIOR, Meta-World, TransCG, polarization, transparent-object and event datasets.
- [ ] Distinguish simulators, task suites, datasets and measurement references. Compare access, license, reproducibility, scene variation, splits and integration cost.
- [ ] Map camouflage and specular materials to polarization, clear objects to polarization and complementary depth, dim scenes to events and active depth, fast motion to events and IMU, textureless surfaces to active depth, camera motion to IMU and events, and clutter to stereo and depth. Treat each as a hypothesis.
- [ ] Recommend one future environment and one additional manipulation task after the initial controlled study.

### P3.6 — Investigate frontier model feasibility

- [ ] Verify whether GUI control is necessary. If access permits, attempt one simple task and optionally repeat with iToF. Record observed outcomes or blockers in D10.
- [ ] Resolve the ambiguous Stage 10 names Astra, Astro, Ashra and ChatGPT Skydive using official sources. Document exact identity or unresolved ambiguity, access, visual inputs, robotics support, API/hardware, privacy and licensing.
- [ ] If feasible, propose a short local or explicitly authorized static visual reasoning demonstration. No private research uploads or paid API calls without authorization. Document access blockers.

### P3.7 — Prepare the research meeting package

- [ ] Combine architecture, inventory tables, validation figures, optimization formulation, policy and benchmark recommendations, trial matrix, cost estimates and collaborator decisions.
- [ ] Follow the twelve summary topics in original Section 8. Link every result to evidence and flag pending items. Full optimization and new training are unnecessary for this meeting.

**Exit gate** Deliver primary-source review, research gap, recommended algorithm, policy and benchmark tables, frontier feasibility assessment and a tracker covering all twelve meeting deliverables.

## Phase 4 — Configurable experimental infrastructure

**Stage 11 and small Stage 12 pilots · P1.** Start after the registry interfaces stabilize. Use existing configuration, grids, scheduling, scene fingerprints and evaluation guards.

### P4.1 — Extend configuration interfaces

- [ ] Add rendering_parameters.yaml, sensor_parameters.yaml, backend_capabilities.yaml and parameter_constraints.yaml under configs/registry/. Generate inventory tables from these sources.
- [ ] Extend existing YAML for backend, rendering method and controls, sensor effects, noise, temporal sampling, profiling, reference settings and experiment metadata. Preserve old configs and explicitly verify resolved values.
- [ ] Support development (128/32), historical (pinned reproduction), reference (convergence validated), fast (existing approximation) and custom (explicit registered values) presets. Keep reference unavailable until P5.1 qualifies it.

### P4.2 — Verify parameters

- [ ] Check types, ranges, compatibility, dependencies and conflicts before GPU allocation. Identify scene rebuild or renderer reinitialization requirements.
- [ ] Apply each value, read back effective settings where possible and verify the expected effect on a deterministic measurement or execution trace. Record implementation and evidence. Reject silent fallback and placeholders.
- [ ] Test unsupported combinations, unchanged legacy configs and parameters that are accepted but ignored.

### P4.3 — Extend the controlled experiment runner

- [ ] Extend existing grid and scheduler for constrained enumeration, dry runs, cost estimates, frozen snapshots, demonstration reuse, paired seeds, checkpoint checks, retries, resumption, GPU budgets, cancellation and aggregate reporting.
- [ ] Declare each job as render, collect, train, evaluate, profile or analyze. Measurement-only runs cannot implicitly train. Preview exact commands and dependencies before launch.
- [ ] Reject missing inputs before scheduling. Retry only transient failures. On cancellation stop queued and child workers, verify process and GPU state and persist cancellation across driver restarts.

### P4.4 — Strengthen provenance

- [ ] Record commit and working tree, scene/task fingerprint, robot, effective rendering and sensor configs, layout, normalization, trajectory and dataset hashes, training seed and settings, weights hash, starts, hardware and software.
- [ ] Store distinct source and target identities for intentional transfer. Reject accidental changes, missing checkpoints, broken links, incompatible resume, altered scene bundles and layout mismatches. Preserve historical artifacts.

### P4.5 — Implement paired analysis

- [ ] Reuse paired evaluation and grouped bootstrap logic. Produce per-seed differences, intervals, coverage, pose errors, failure counts, runtime uncertainty, modality errors, comparison tables, Pareto frontiers and noninferiority tests.
- [ ] Keep related starts together. Separate uncertainty across starts from seed variability. Validate with known synthetic ties, wins, losses, missing pairs and swapped ordering.

### P4.6 — Execute a small infrastructure pilot

- [ ] Use existing checkpoints and four representative trajectories × two views × five motion stages where applicable. No new training.
- [ ] Repeat identical settings, compare 128/32 with 256/64 as a combined change, 128/16 with 128/32 for sampling, fixed spp with varied path depth and matched-spp fast versus physical.
- [ ] Test invalid parameters, interruption and resume, cancellation, missing checkpoints and provenance mismatches. Record estimated and actual costs, reproducibility and effective values.

**Exit gate** Legacy settings still work. All active parameters have tests. Invalid combinations fail early. The pilot reproduces results, preserves hashes and respects cancellation. Link the runner, manifests, commands and pilot report.

## Phase 5 — Systematic fidelity and optimization experiments

**Stages 12–13 · P1/P2.** Require a successful pilot and relevant baseline gates. Freeze the scientific comparisons and cost budget before launching.

### P5.1 — Establish a converged simulation reference

- [ ] Extend the existing render sweep for spp, film size, maximum path depth, material models and relevant sensor parameters. Separate material scenario changes from numerical convergence.
- [ ] Use at least three independent render seeds for screening and five for reference selection. Estimate repeated-render noise and changes in modality-specific errors.
- [ ] Preregister tolerances before selection. Choose the cheapest configuration meeting them across two successive increases. Document unresolved convergence and label this a simulation reference without physical calibration.

### P5.2 — Execute single-parameter ablations

| ID | Variable | Controls |
|---|---|---|
| A1 | Spp | 128 px, fixed renderer |
| A2 | Film resolution | 32 spp |
| A3 | Path depth | 128/32 |
| A4 | Denoising | Fixed renderer, inputs and seeds |
| A5 | Noise | Fixed scene and transport |
| A6 | Backend | Matched RGB camera |
| A7 | Fast versus physical | Matched sampling and trajectory bank |
| A8 | Temporal sampling | Identical motion and timing reference |

- [ ] Use the verified P1.7 candidate subset. Freeze all other controls, log effective values and compare measurements before policy evaluation.
- [ ] Advance only configurations with a documented cost opportunity or important physical effect. Archive rejected settings and reasons.

### P5.3 — Investigate interactions

- [ ] Select pairs supported by screening evidence. Candidates include resolution × spp, spp × denoising, depth × material, lighting × exposure, polarization × angle, event subframes × speed and iToF multipath × geometry.
- [ ] Begin with two-level factorial pairs. Use a small constrained space-filling design after sensitivity analysis. Avoid a full Cartesian sweep.

### P5.4 — Evaluate frozen ACT sensitivity

- [ ] Use existing weights, identical starts, success criteria and action settings. Prioritize meaningful cost or measurement differences.
- [ ] Report success, coverage, final position and yaw errors, contact loss, overshoot, off-line pushes, sensor removal, observation and inference latency.
- [ ] Interpret as sensitivity to the observation distribution. Reserve training-fidelity conclusions for matched training evidence.

### P5.5 — Selective configuration-specific training

- [ ] Require separate approval and a distinct scientific hypothesis that frozen weights cannot resolve. The canceled resolution-only campaign stays canceled.
- [ ] For approved comparisons, use matched trajectories where valid, identical data and update budgets, ACT seeds 0–2 and paired starts. Determine confirmatory trial counts from historical paired outcomes and preregistered power analysis.
- [ ] Evaluate each policy on its own sensor implementation first. Add common held-out reference evaluations to test training fidelity. Keep the training-by-test transfer matrix separate.
- [ ] Account for sensor capacity, normalization, action space, history and missing inputs. Report uncontrolled differences.

### P5.6 — Establish Pareto frontiers

- [ ] Plot rendering time versus measurement fidelity, sensor latency versus fidelity, cost versus success, GPU-hours versus success, latency versus deadline misses and cost versus generalization.
- [ ] Identify nondominated configurations with uncertainty. Retain modality-specific measures. Avoid arbitrary composite fidelity scores.

### P5.7 — Evaluate automatic configuration

- [ ] Compare manual, converged reference, cheapest eligible setting, random search and the selected constrained optimizer. Use equal search budgets and constraints where applicable. Include selection overhead.
- [ ] Separate optimization data from final confirmation. Report feasibility, cost reduction, retained task performance, evaluations used, constraint violations, overhead and held-out performance.

### P5.8 — Evaluate generalization

- [ ] Advance from held-out Kitchen1 starts to changed lighting/materials, alternative viewpoints, diningroom, ultramodern, a selected new task and an additional policy only if justified and authorized.
- [ ] Evaluate fixed configurations without retuning first. Report configuration transfer, policy transfer and environmental shift separately. Keep three-room training deferred until single-room evidence warrants expansion.

### P5.9 — Compare fixed budgets and realistic timing

- [ ] Compare equal observations, equal updates, equal wall time and equal GPU-hours as distinct experiments.
- [ ] Use measured delay distributions where available. Model observation delay, inference delay, jitter, absent measurements, late sensors and missed deadlines. Record whether physics advances during delays.
- [ ] Compare intact and outage performance with auxiliary sensor dropout. Report costs as well as protection. Keep real hardware calibration deferred.

### P5.10 — Resolve blockers and finalize

- [ ] Revisit expert qualification, polarization occlusion, stereo diagnostics, event temporal limitations, iToF multipath, unsupported effects, hardware constraints and inconclusive statistical comparisons.
- [ ] For each blocker record affected claims, evidence, reproduction, next test and resolution or explicit deferral. Continue independent work while blocked.
- [ ] Publish reference, ablations, interactions, downstream sensitivity, frontiers, optimizer comparison, generalization scope, costs, limitations and answers to each research question.

**Exit gate** Each claim links to a validated comparison and reproducible artifact. Clearly identify incomplete evidence. A deferred or blocked task cannot count as verified.

## 4. Experimental quality requirements

### Statistics

| Requirement | Initial rule |
|---|---|
| Render seeds | Three screening, five reference |
| ACT training seeds | 0, 1, 2 |
| Evaluation starts | Initially 128 paired starts per seed and view |
| Uncertainty | 95% intervals, 10,000 bootstrap repetitions |
| Resampling | Preserve paired conditions, views and related start quartets. Report seeds separately. |
| Gain | Positive difference for every training seed and a positive paired lower confidence bound |
| Confirmation | Select trial count through paired power analysis. Apply Holm correction within preregistered confirmatory families. |
| Screening | Explicitly exploratory |

Freeze hypotheses, primary outcomes, margins, pairings, exclusions, splits and comparisons before confirmation. Report success as the primary downstream outcome, alongside coverage, position in mm, yaw in degrees, completion and failure categories. Preserve the full original Section 5 metric inventory. Distinguish percentage points from relative percent.

### Engineering checks

Run targeted checks for touched behavior, then applicable repository checks. Record the command, environment, exit status and failures. Document any unavailable check.

~~~bash
make lint typecheck
make test
make check-patches
uv run pytest -m gpu
make smoke
~~~

Use uv for dependencies. Run GPU and simulator checks on appropriate hardware after inspecting existing jobs. Smoke-test each expensive job family first. Preserve provenance-bound source versions, freeze trajectories, reuse measurements only when scientifically valid and isolate profiling from throughput tests.

## 5. Next research meeting tracker

Use the [living answers and evidence](meeting-answers.md) for current status. IDs below are stable. D07, D08 and D10 are next-meeting priorities even though the original engineering priority was P1.

| ID | Deliverable | Phase | Priority |
|---|---|---|---|
| D01 | Rendering parameter inventory | 1 | P0 |
| D02 | Sensor parameter inventory | 1 | P0 |
| D03 | Optimization proposal | 3 | P0 |
| D04 | Corrected computational profiling | 2 | P0 |
| D05 | Isaac Sim versus Mitsuba comparison | 2 | P0 |
| D06 | Practical training cost estimates | 2 | P0 |
| D07 | Robot policy survey | 3 | P1 |
| D08 | Benchmark and dataset survey | 3 | P1 |
| D09 | Baseline and sensor validation | 2 | P0 |
| D10 | Pretrained model feasibility | 3 | P1 |
| D11 | Proposed matrix, trial counts and compute | 3–4 | P0 |
| D12 | Presentation-ready meeting summary | 3 | P0 |

Prepare the meeting package after Phases 1–3 using the proposed matrix. Append Phase 4 pilot evidence when available. The meeting does not depend on expensive training or full optimizer implementation.

## 6. Artifact management and publication

Keep reusable research documentation, config registries, source and automated tests in the repository. Keep active workloads, regenerable caches, large datasets, logs and intermediate weights on scratch under the configured output root. Publish selected checkpoints, small evidence files, manifests, tables, visuals and completed reports under the configured results root.

Proposed publication tree relative to SENSOR_SIM_RESULTS_DIR:

~~~text
visionsim-rl-fidelity/experiment/
├── README.md
├── plans/
├── decisions/
├── manifests/
├── baseline/
├── parameter-inventory/
├── profiling/
├── sensor-validation/
├── backend-comparison/
├── literature/
├── optimization/
├── experiments/
├── tables/
├── figures/
├── videos/
├── meeting/
└── reproduction/
~~~

Maintain a central index, evidence hashes and links to immutable historical packages. Keep generated files out of git. Do not hard-code machine-specific settings in implementation or configs.

### Milestone closeout template

- [ ] Record phase, task IDs, date, branch, commit, working-tree state and status.
- [ ] List completed tasks, modified/new files, exact reproduction commands and tests.
- [ ] Link measured results, plots, manifests and resource usage. Show estimates separately.
- [ ] Record failed tests, unresolved assumptions, limitations and downstream impact.
- [ ] Record decisions, recommended next actions and any decisions for collaborators.
- [ ] Update the progress checklist and handoff with running processes or confirmation that work stopped.

## 7. Recommended execution order

1. Preserve and reconcile implementations to protect previous improvements.
2. Audit rendering and sensing parameters for the meeting.
3. Repair frozen evaluation paths without retraining.
4. Correct profiling to establish cost measurements.
5. Qualify expert and sensor behavior before interpreting claims.
6. Compare Isaac native RGB with Mitsuba under matched conditions.
7. Complete parallel literature and optimization research.
8. Deliver the meeting package and identify outstanding decisions.
9. Implement configurable experiment infrastructure.
10. Execute controlled fidelity ablations.
11. Evaluate automatic configuration against simple baselines.
12. Expand generalization and fixed-budget comparisons when justified.

**Next handoff action** Follow the latest progress.md entry. Update meeting-answers.md and preserve the original specification. Training is deferred.
