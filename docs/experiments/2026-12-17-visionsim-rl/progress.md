# VisionSim-RL progress and handoff

[December 17 meeting answers and open items](meeting-answers.md)

## December 18, 23:13 HST evidence snapshot

[December 17 transcript audit](dec17-deliverables.md) maps the closing recap, technical questions and longer-term suggestions to D01–D12. The four tables exist. Later delivery is unverified. Keep the frontier trial deferred. Update the deck before reuse. Native stereo and LiDAR support, newer π release availability, convergence cost and causal event benefit remain open.

The easy regression completed 8/8 jobs with 51/90 successes. The wider mount kept both targets present in all 4,224 tested approach frames. Both left captures lack final audit files, with partial held-out data. The [screen](/mnt/scratch/cmoore/sensor-sim/runs/act18/screen.log) and [right-view worker](/mnt/scratch/cmoore/sensor-sim/runs/act18/right.log) timed out. Verify and finish the pinned captures before rescheduling. The December 18 CPU log recorded 516 passes, one skip and 24 deselections. During this records review, main registry validation returned no errors for 158 entries. No campaigns restarted.

## Offline ACT review — December 18

[Meeting update](meeting-answers.md#priority-1-follow-up-december-18) · [Evidence and protocol](priority-one-act.md). No GPU campaign or timing benchmark started. Leave the separate sensor audit worktree and its jobs alone. The easy physical RGB regression dry run lists eight jobs. Run only after audit integration. Four actions remain a candidate. The main issues are direction-dependent framing, approach errors, sparse polarization features and losing threshold crossings before withdrawal.

Timing schema 2 in evaluate.py changes the source digest. Before editing, the preserved study hash matched 85c6312bab490d760da17ae90ec049cfb094549cefab5c7496e2076bd24374a9. Source, scripts and configs were saved under diverse18/priority-one/before-timing.tar.gz. Keep historical verification on that source. Use new run directories and fresh data for the audited stack.

**Checks.** With CUDA hidden, 86 targeted checks passed. The final CPU suite passed 510 with one CUDA lighting skip and 24 deselections. A broader run begun before the final timing field was added passed 513 with 22 skips. Ruff and Pyright passed. GPU and Isaac validation remain deferred.

## ACT follow-ups complete — December 18, 12:53 HST

[Meeting results](meeting-answers.md#visible-t-results) · [Evidence](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/visible-t-2026-12-18/) · [Rebuild](phase-5-matched-act.md#visible-training-and-stopping-follow-ups)

All 27 fits and 45 new evaluations verified. The separate finish service completed the remaining stages after withdrawal capture resumed and the terminal coverage check was corrected. The frozen visible follow-up used visible_horizons.py. Include horizons when regenerating the report. The previous interrupted workers supplied no evaluation scores. No ACT jobs remain queued. Keep the trained artifacts under diverse18 on scratch and the published summaries in the project results folder.

RGB diversity gained 7.03 pp versus fixed orange. Withdrawal demonstrations alone and doubling demonstration count were inconclusive. Increasing training to 25,000 updates gained 6.51 pp. The strongest left-view variant reached 91/384 with two actions. Compare on fresh starts and the other view before selecting a baseline. There is no agreed competence floor. Systematic optimization stays open.

Validation on main at 041a932 with working changes used make test (508 passed), uv run pytest -m gpu with the control17 bank (21 passed), make lint typecheck, make check-patches and make smoke (ready=1, view_matched=1). All exited 0. Logs under diverse18/final-*. Local links checked in progress, meeting answers and Phase 5. No edits to the separate sensor-method-audit worktree.

## Sensor method audit merged into main — December 19

- `make smoke` passed on the branch at `779c01c`: 80 kitchen1 steps under Isaac Sim, `ready=1`, `view_matched=1`.
- Main's work from after the 09:12 base was committed as `5452d98` on top of `73ea2bf`. The branch was then merged as `2fb49a5`, with no conflicts. Branch `sensor-method-audit` and its worktree were deleted.
- Merged main: 563 CPU and 28 GPU tests pass; Ruff, Pyright and `make check-patches` clean.
- Main is now at layout 8. Demos and checkpoints at layouts 5 and 7 must be collected again before training or evaluation. Details: [audit, Closing](sensor-method-audit.md#closing-the-audit-2026-12-19).

## Sensor fixes, Phase C decisions and merge check — December 18, evening HST

- **Committed** on branch `sensor-method-audit`: `32b6c88` (Phase C) and `779c01c` (decisions). Main is unchanged at `041a932`.
- **Dark-pixel events (decision: recommended option).** The event log floor rose from 1e-4 to 3e-3 radiance and scales with the scene's light. Measured on 20 recorded kitchen1 Push-T steps at 256 sub-frames:
  - the 99th percentile log change between adjacent sub-frames is 0.10 at 1e-3–3e-3 and 0.04 at 3e-3–1e-2;
  - the dark-pixel share of events fell from 86 % to 10 %;
  - growth from 16 to 256 sub-frames fell from 2.66× to 1.19×;
  - lit-pixel events are unchanged.
  Data: `sensor-fixes/floor-study.json`.
- **Gyroscope noise (decision: keep VisionSIM's convention).** It reads 0.17 °/s rms against the data sheet's 0.1 °/s, and this is stated in the code, the registry and `sensors.md`.
- **Checks:** 552 CPU and 28 GPU tests pass; Ruff and Pyright clean. Pyright had 3 errors in `wrist.py` at `32b6c88`; they were fixed in `779c01c`. kitchen1 end-to-end (30 steps): no readback mismatch. Its timing is not comparable, because two other GPU jobs ran at the same time. `make smoke` was not run.
- **Merge check:** no conflicts if main's post-09:12 work is committed on top of `73ea2bf`. The merge retires main's layout-5 demos and checkpoints (`require_layout`). Details: [audit, Before closing](sensor-method-audit.md#before-closing-the-audit).

## Sensor fixes, Phase C — December 18, 18:31 HST (branch sensor-method-audit)

Phase B committed on the branch (`81d7960`). Phase C done in the worktree, not committed; main untouched.

**Changes:**
- Events read ln radiance with adaptive ESIM sub-frames (at most 16, chosen on lit pixels); v2e runs in HDR mode with a new VisionSIM patch.
- Physical iToF is a frozen Dr.Jit phasor tracer at 100 + 120 MHz, unwrapped over 7.49 m (10 ms per snapshot).
- RGB, stereo and polarization pixels are real sensor blocks (D405 Bayer with 8-bit sRGB; IMX250MZR).
- RGB and stereo have a 10 ms exposure blur (assumed).
- The BMI088 output stage adds per-episode errors and 145/47 Hz filters.
- The arm is `pplastic`.
- A cheap approximate tier exists as an option.

`LAYOUT_VERSION` 8 invalidates every modality; experiment configs pin the old behaviour.

**Decisions:** no temporal polarization averaging; no light recalibration (−6 %, 0 %, +24 %); arm plastic; dual frequency.

**Measured:**
- kitchen1 DoLP: render 0.051–0.054, Phase B film-scale mosaic 0.22–0.26 (a demosaic artefact), sensor blocks 0.057–0.061.
- Events, lit pixels: median count error 0.35 → 0.20 with 14.2 renders.
- Cheap tier: 7.1 ms and 14.6 dB against matched 10.0 ms and 18.2 dB; not adopted.
- kitchen1 end-to-end: 0.48 s per paired step, no readback mismatch, iToF 41–45 % valid (gripper saturation and emitter shadow).

**Open:** dark-pixel events grow with sub-frames; gyroscope 0.17 °/s rms against the data sheet's 0.1 °/s.

**Checks:** `make test` selection 551 passed; GPU suite with the control17 bank 28 passed; check-patches, Ruff, Pyright clean. Not run: `make smoke`. [Report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md#phase-c-results-2026-12-18).

**Next:** decide the two open items, commit Phase C, collect demos at layout 8.

## Sensor fixes, Phase B — December 18, 15:01 HST (branch sensor-method-audit)

Phase A committed on the branch (`73ea2bf` base, `d1f8409` Phase A). Phase B done in the worktree, not committed; main untouched. Decisions: saturated iToF pixels are invalid with all taps 0, the Azure Kinect convention, no HDR model (AF0130 HDR details not public); OpenCV added for an SGM disparity check. Changes: room `diffuse` BSDFs become `pplastic` (GGX, α 0.4, η 1.5); physical polarization goes through an IMX250MZR DoFP model (extinction ratio 300, mosaic, Poisson–Gaussian noise, demosaic); path depth 8 for every render; iToF read noise 6 e⁻ (AF0130); `phase_mae` wraps. `LAYOUT_VERSION` 7 invalidates every modality except the IMU; experiment configs pin `room_material: diffuse` and `max_depth: 0`. Measured: plane DoLP within 0.0004 of Atkinson–Hancock and Fresnel at 20–70°; kitchen1 physical DoLP median 0 → 0.0054, approximate 0.052 (formula overstates about tenfold); the DoFP noise floor (median 0.086) exceeds the signal; depth 8 loses ≤ 0.01 % luminance; iToF 37.7–37.8 % invalid, scene median error 13.0–14.4 mm; SGM recovers a textured plane within 0.17 px but kitchen1 fake views are too textureless (3.6–6.0 px). Checks: `make test` selection 536 passed; GPU suite with the control17 bank 26 passed; check-patches, Ruff, Pyright clean. Not run: `make smoke`. [Report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md#phase-b-results-2026-12-18). Next: collect demos at layout 7, then C2 (event sub-frames) and C1 (phasor iToF).

## Sensor fixes, Phase A — December 18, 10:06 HST (branch sensor-method-audit)

Phase A of the [audit plan](sensor-method-audit.md#status-updated-2026-12-18) is done in the worktree /home/cmoore/sensor_sim-sensor-method-audit, not committed. Main and the running campaign are untouched. Decisions: `fast` renamed `approximate` (old names still load), room surfaces become `pplastic` in B1, BMI088/D405/IMX250MZR/AF0130 as the reference parts, Phase C budget approved. Changes: IMU rounding moved to physical with the BMI088 ADC and noise; approximate IMU exact; `pose_dt` required; v2e and IMU arguments explicit; approximate iToF gets the 1/d² amplitude; S3 dropped; physical iToF sums the taps of 4 × 4 first-hit samples per pixel (28–36 ms per snapshot). `LAYOUT_VERSION` 6 invalidates IMU and iToF demos and checkpoints. Checks: `make test` selection 523 passed, 25 deselected; GPU iToF test passed; Ruff and Pyright clean; one kitchen1 end-to-end run of both stacks with no readback mismatches. Not run: `make smoke`, GPU suite with a replay bank. Fact checks: the D405 is passive; DoFP cameras measure S0–S2 only; `pplastic` follows Baek's structure but defaults to Beckmann and fixes ks at 1. Confirmed: physical iToF saturates on the gripper (40–47 % of pixels more than 5 cm off). [Report for the next meeting](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md). Next: B1, B2, B3 and the iToF exposure decision, then collect again, then C2 and C1.

## Sensor method audit — December 18 (branch sensor-method-audit)

[Audit and plan](sensor-method-audit.md). Literature definitions of approximate and grounded methods for all six sensors, checked against the code. Docs only; no sensor code changed. Measured: VisionSIM and fast IMU estimator errors (0.027 and 0.062 m/s² on a 5 Hz, 1 cm oscillation) are below the 0.18 m/s² noise floor. Pending decisions: polarization materials (B1), stack naming, target hardware, and Phase C budget.

## ACT primary results — December 18, 10:24 HST

All 30 primary jobs finished. [Visible results](meeting-answers.md#visible-t-results) give RGB 66/768, multimodal 33/768 and left state-only 0/384. Corrected the report to use post-action terminal coverage. Preserved all original scores. Targeted checks passed (35). The finishing service rechecks outputs before running the remaining comparisons.

## ACT continuation — December 18, 09:43 HST

All 15 primary fits completed. Three evaluation processes stalled and were stopped. Six finished fits were preserved at restart. Evaluations now group by appearance and restore paired seed order. The withdrawal bank and its three capture splits passed after resuming the final 11 held-out episodes. All four stage input checks and 34 targeted tests passed. The original capture process exit is recorded in continuation.log. A separate [finish service](../../../scripts/experiments/visible_finish.sh) waits for visible-t-followup and visible-t-fits, checks saved outputs and completes the withdrawal evaluations. See [meeting answers](meeting-answers.md#december-18-decision-and-results).

## Earlier work — December 18, 08:05 HST

Expert test passed. Original 115/128 and withdrawal 128/128 on identical resets. The new bank is being generated. Primary state-only fit passed its mask check. All six stopping checkpoints passed training identity checks. Held-out probes and late learning curves are summarized in [meeting answers](meeting-answers.md#matched-act-on-the-concealed-t). Targeted Ruff and shell syntax checks passed.

## Earlier work — December 18, 07:43 HST

Matched campaign finished at 02:56 HST. All 48 main jobs and 18 diagnostics passed. Rechecked final coverage against all 12 matched traces. RGB scored 37/768 and multimodal 93/768. Removing polarization gave 0/768. See [meeting answers](meeting-answers.md#december-18-decision-and-results) for recovery, stopping counts, monochrome test, timing and the inline review.

Both visible capture audits are present under /mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216/diverse18/original. The visible-t-primary, visible-t-expert and visible-t-fixed-capture user services started. [Continuation](../../../scripts/experiments/visible_campaign.sh) runs as visible-t-followup. Check primary.log, expert.json, continuation.log and visible-results.json before claiming completion. Keep the source pinned. Targeted visible, registry, statistics and preset tests passed (33). No optimization or reference qualification yet.

## Earlier work — December 17, 23:36 HST

[Phase 0–4 catch-up and 3,072-episode recount](phase-0-4-review.md). Rechecked trace order and final success. The two new training archives passed with identical action traces. A concurrent right held-out worker completed and audited 2,500 frames, then published them into the active run. Main capture remains active. Cross-view verification is pending. Verified the scheduler can overlap one fit with three evaluations and added parallel post-run diagnostics (three removal evaluations and two pose probes). Keep latency isolated. No new policy result yet.

## Earlier update — December 17, 23:20 HST

[Phase 5 matched ACT run and review](phase-5-matched-act.md) supersedes earlier training deferrals. The split renderer passed GPU and smoke checks. Phase 4 replay and historical analysis were rerun. Capture is active in visionsim-split128.service. Keep src unchanged until the queue finishes. Verify results before making a success claim. P3.6 remains deferred.

## Historical decision — December 17, 18:38 HST

Use matched 128 px at 32 spp for future ACT training. No training requested now. The older 48-job queue remains canceled. A separate matched128-pilot under O was interrupted during the first RGB fit. Its training log reported missing held-out data. Exclude this run and do not resume it. The matched128-pilot service and worker stopped, with no GPU compute processes on recheck. No new matched result. P3.1–7 are next for meeting preparation. Update meeting-answers.md alongside this file.

## Update — December 17, 19:45 HST

Phases 3 and 4 are complete for the measurement-only scope; P3.6 is skipped at the researcher's request. Nothing is running: `nvidia-smi` shows no compute processes. No training happened, because neither phase requires it (P4.6 specifies existing checkpoints). No model download and no external API call. New work:
- the proceedings sweep and full reads of five papers;
- the power analysis and Holm correction;
- `--preset` on the CLI;
- `sensors.max_depth` with renderer readback for every sensor setting;
- the job runner [fidelity_jobs.py](../../../scripts/experiments/fidelity_jobs.py);
- a GPU pilot with live cancellation and resume;
- the deck updated and re-rendered.

Scratch is `$O/visionsim5`, and evidence is published at `/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/`. Checks at 19:40:
- `make test`: 500 passed, 23 deselected.
- `uv run pytest -m gpu` with `SENSOR_SIM_REPLAY_BANK=$O/control17/bank`: 20 passed.
- `make lint typecheck`, `make check-patches` and `make smoke`: all pass (smoke `ready=1`).

Still uncommitted on main at 041a932, mixed with the researcher's earlier edits.

Next: the team chooses ε (power table in [Phase 3](phase-3-research.md#p32--problem-formulation)) and the latency deadline. Then P5.1 sets the converged reference, and P5.4 runs frozen ACT sensitivity at 16 spp, depth 4 and the fast stack through the runner from the cfbd179 worktree.

## Update — December 17, 19:15 HST

Phase 3 research and the Phase 4 replay pilot are recorded. Nothing is running: no sensor_sim processes, and `nvidia-smi` shows no compute processes. No training, model download or external API call happened. The pilot (14 jobs, 280 RGB+polarization observations) finished at 18:51. Scratch is `$O/visionsim4`. Published outputs are in `/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/` (slides, PNG charts, inventory, pilot-summary.json). The work is uncommitted on main at 041a932, mixed with the researcher's earlier uncommitted edits. Review before committing. `make test` passed with 479 tests, and Ruff, format and Pyright are clean.

Next: the team chooses the noninferiority margin and the latency deadline. Sweep RSS 2025–2026 and CoRL 2025 proceedings (P3.1). Confirm the frontier model's identity with George (P3.6). Follow the Phase 4 next steps.

Checklist: [implementation plan](implementation-plan.md). Phase records: [Phase 1](phase-1-system-and-parameters.md) · [Phase 2](phase-2-baseline-and-validation.md) · [Phase 3](phase-3-research.md) · [Phase 4](phase-4-experimental-infrastructure.md).

| Task | Status | Updated (HST) | Evidence | Blockers | Next action |
|---|---|---|---|---|---|
| P1.1 | Verified | 2026-12-17 15:10 | [Phase 1, P1.1](phase-1-system-and-parameters.md#p11--development-baseline); baseline/p1.1 | — | — |
| P1.2 | Verified | 2026-12-17 15:10 | [P1.2](phase-1-system-and-parameters.md#p12--pipeline-trace) | — | — |
| P1.3 | Verified (cost columns partly measured) | 2026-12-17 15:10 | [P1.3](phase-1-system-and-parameters.md#p13--sensor-implementation-audit) | 32 spp per-sensor costs | P2.2, P2.3 |
| P1.4, P1.5 | Verified | 2026-12-17 15:10 | configs/registry, parameter-inventory/ | — | Keep entries current as code changes |
| P1.6 | Verified with documented gaps | 2026-12-17 15:10 | backend_capabilities.yaml, mitsuba-capabilities.json | Isaac RTX untested | P2.4 |
| P1.7 | Verified | 2026-12-17 15:10 | search_space.yaml, parameter-inventory/summary.md | Six factors pending | P4.1, P4.2 |
| P2.1 | Verified | Dec 17 | 2 smoke, 4 timing, 12 frozen | Transfer degraded | Preserve historical settings |
| P2.2–3 | Measured | Dec 17 | 66 profiles and split timing | Some short GPU sample windows | Test pose reuse |
| P2.4 | Diagnostic | Dec 17 | 5 paired camera poses | Material and light differences | Match shading before quality claims |
| P2.5 | Qualified for withdrawal only | Dec 17 | 128/128 new reserved | Original expert failed | Version any new bank |
| P2.6 | Screening complete | Dec 17 | Six sensor checks | Hardware and causal evidence deferred | See report |
| P2.7 | Implemented | Dec 17 | Cost calculator and checks | Capture sensitivity to contention | Use measured rates |
| P2.8 | Screened | Dec 17 | Workers 1–3 | No new policy fits | Two replay workers |
| P3.1 | Done | Dec 17 19:45 | [Matrix, sweep and gap](phase-3-research.md#p31--related-work-and-research-gap) | — | Optional manual pass of RSS 2026 and CoRL 2025 title lists before submission |
| P3.2 | Done; ε is a team decision | Dec 17 19:45 | [Formulation and power table](phase-3-research.md#p32--problem-formulation), power.json | Margin ε and latency budget | Decide at the meeting |
| P3.3 | Done | Dec 17 19:15 | [Method table](phase-3-research.md#p33--optimization-methods) | — | Equal-budget comparison in P5.6–7 |
| P3.4 | Done | Dec 17 19:45 | [Policy table](phase-3-research.md#p34--robot-policies); forward times measured Dec 11 | — | No training. Keep ACT. |
| P3.5 | Done | Dec 17 19:45 | [Benchmark table](phase-3-research.md#p35--benchmarks-datasets-and-tasks); Arena catalog checked | — | Scope Isaac Lab Franka stack |
| P3.6 | Skipped by request | Dec 17 19:45 | [Feasibility](phase-3-research.md#p36--frontier-model-feasibility-d10) | Skydive is macOS only. External data requires authorization. | Confirm model with George when resumed |
| P3.7 | Updated | Dec 17 19:44 | Seven-slide PPTX and PDF rebuilt; charts in meeting-answers.md | Final matrix waits on ε | Slide review |
| P4.1–5 | Done (measurement scope) | Dec 17 19:45 | [Phase 4](phase-4-experimental-infrastructure.md#what-exists) | No single merged provenance schema; `room_colors` not read back | — |
| P4.6 | Done | Dec 17 19:45 | [Pilot](phase-4-experimental-infrastructure.md#p46-pilot), phase4/ | No policy evaluated at new settings (P5.4) | P5.1, P5.4 |

## Phase 2 handoff — December 17

Read the [Phase 2 report](phase-2-baseline-and-validation.md) and [published evidence](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/). Scratch is under the plan's O/phase2. The detached sensor_sim-cfbd179 worktree supports historical replay. Keep fresh training canceled. Consider Phase 3 research next. No new campaign is implied. The old status below is archival.

## Handoff — 2026-12-17 15:10 HST

- **Running** Nothing started in this session is running. No systemd unit was created or started. k17-wrist.service is still in its failed state from 07:58.
- **Repository** main at 041a932, 21 commits ahead of origin/main, not pushed. Branches rq1-phase1, kitchen17, default128, wrist17 and integrate17 and their worktrees are removed; all commits are in main's history. The researcher's uncommitted edits are restored in the working tree (copy of the original diff: baseline/p1.1/main-uncommitted-357eddc.patch). Remaining worktrees: sensor_sim-layout5-run and /tmp/sensor_sim-team-report (both detached at e60cca9, not touched).
- **Evidence** /mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/p1.1 and parameter-inventory (sha256.txt in each). Smoke run folder /mnt/scratch/cmoore/sensor-sim/runs/smoke/20261217-232930-b3c3742.
- **Unchanged** X, Y and H run folders. The canceled fresh 128/32 campaign was not restarted.
- **Note for P2.1** Main refuses the reference checkpoints (observation digest 50c572e4… against registered f93c24e7…). Run P2.1 from `git worktree add --detach ../sensor_sim-cfbd179 cfbd179`, with PYTHONPATH and UV_NO_SYNC=1 set.
