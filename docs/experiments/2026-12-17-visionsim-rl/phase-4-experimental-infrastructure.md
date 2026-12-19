# Phase 4 — Configurable experimental infrastructure

[Meeting answers](meeting-answers.md) · [Plan](implementation-plan.md#phase-4--configurable-experimental-infrastructure) · [Progress](progress.md) · [Phase 3 research](phase-3-research.md)

**Created** December 17, 2026 HST · **Updated** 19:45 HST · **Branch** main at 041a932 with uncommitted changes · **Status** Exit gate met for the measurement-only scope. Presets are wired into the CLI, a single path-depth control exists, and every sensor setting is read back from the renderer or listed with a reason. A job runner provides kinds, gates, retries and verified cancellation. Paired analysis adds Holm correction and power. The GPU pilot reproduced results, preserved hashes and respected cancellation. No policy was trained or evaluated: P4.6 calls for existing checkpoints and no new training.

Evidence: [phase4 results folder](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/) (published JSON and logs). Bulky outputs are on scratch at `B5=/mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216/visionsim5`.

## What exists

| Task | Implemented | Evidence |
|---|---|---|
| P4.1 Configuration | The four registry files. `sensor-sim <command> --preset development\|historical\|fast` (shared resolver [presets.py](../../../src/sensor_sim/presets.py)) sets film, spp, stack and path depth. `reference` and `custom` are refused. A `--set` of a preset key or `--version` together with `--preset` is a conflict, not a silent override. Unrelated overrides still apply. Every experiment YAML loads unchanged with legacy depth. | [test_presets.py](../../../tests/test_presets.py); `--preset reference` exits 1 in 0.15 s without creating a run folder ([cli.log](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/invalid/cli.log)) |
| P4.2 Parameter verification | New `sensors.max_depth` sets every Mitsuba path tracer: the Stokes wrapper and the three RGB-family AOV wrappers. 0 keeps the legacy depths (RGB unbounded, Stokes 8). [readback.py](../../../src/sensor_sim/sensors/mitsuba/readback.py) traverses the loaded integrators, because Stokes prints no nested settings. It reads film size and depth per scene, and the session, wrist and camera attributes the emulators use. `mismatches()` lists any difference from the config. Every `SensorConfig` field is either read back or listed with the reason it is not (`renderer`, `extra`, `room_colors`); a test enforces the split. The replay runner stops on any mismatch. `render.max_depth` is registered as verified. | [test_render_controls.py](../../../tests/test_render_controls.py): 3 CPU tests, 7 GPU cases passed on kitchen1 replay states. [readback.json](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/readback.json) |
| P4.3 Runner | [fidelity_jobs.py](../../../scripts/experiments/fidelity_jobs.py) runs a declared plan. Kinds: render, collect, train, evaluate, profile, analyze. It is a dry run by default, printing commands, dependencies and estimates. Before scheduling it rejects: unknown kinds; collect or train without `--allow-training`; a sensor-sim subcommand that contradicts the kind; training scripts in measurement jobs; unknown or cyclic dependencies; missing inputs; checkpoints whose weights differ from `metrics.json`; and provenance that differs from the job's config, checked with the job's own environment so cfbd179-pinned jobs check against cfbd179. Each job runs in its own process group with a log and an optional GPU-memory budget. Only signal kills are retried; a nonzero exit or timeout stops the queue. Finished jobs are skipped on resume after their output hashes are checked. Cancellation writes a persistent `CANCELLED`, stops the group, and records leftover processes and GPU holders. `--clear-cancel` archives the runner's marker and each job's own marker. For multi-GPU training grids, [grid.py](../../../scripts/experiments/grid.py) remains the scheduler (memory-fitted placement, OOM and crash retries). | [test_fidelity_jobs.py](../../../tests/test_fidelity_jobs.py) (rejections, resume, drift, retries, timeout, cancellation of a grandchild). GPU run below. |
| P4.4 Provenance | Training and evaluation runs already record: commit and dirty state, resolved config, Python, host and GPU (`RunRecord`); scene and observation digests (`scene_provenance`); data hashes (`training_plan`); and weight hashes. The replay manifest adds source-file hashes, the trajectory bank digest, per-trace seeds and hashes, and GPU and driver. The runner links them: every finished job records its kind, attempts, estimated and actual seconds, output hashes and checkpoint weight hash. There is no single merged schema; each record keeps its own. | `$B5/queue/done/*.json`, [replay manifest](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/replay/manifest.json) |
| P4.5 Paired analysis | [fidelity_stats.py](../../../scripts/experiments/fidelity_stats.py) adds: a one-sided grouped-bootstrap noninferiority test with p-value and verdict (noninferior or inconclusive); Holm adjustment within a family; a normal-approximation power and sample size; a simulated power from resampled observed quartets; and bootstrap intervals for latency median and p95. [fidelity_summary.py](../../../scripts/experiments/fidelity_summary.py) now reports noninferiority p-values per margin and an exploratory Holm family across stacks. | [test_fidelity_stats.py](../../../tests/test_fidelity_stats.py) (ties, wins, losses, swapped order, missing outcomes, known Holm cases, power against simulation). [power.json](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/power.json) |
| P4.6 Pilot | Replay pilot rerun through the runner, with a live cancellation, a refused restart, a resume, invalid-input and provenance cases, and estimated versus actual cost. Details below. | [phase4 folder](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/) |

**Provenance consequence.** `scene_provenance` hashes `sensors/mitsuba/wrist.py` and the resolved sensor settings. This change edits that file and adds `sensors.max_depth`, so the observation digest on main changes again. Main already refused the 48 RQ1 reference checkpoints after the wrist17 merge. Frozen evaluations of those checkpoints still run from the cfbd179 worktree, and the runner's provenance gate confirms which environment matches (below).

## P4.6 pilot

### Replay through the runner, with live cancellation

Plan [plan.json](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/plan.json) has three jobs: `replay` (profile, 14 cases, GPU budget 4,000 MiB), then `summary` and `power` (analyze).

1. **Cancel.** After 3 of the 14 replay cases had finished, SIGTERM went to the runner, while the replay process held 724 MiB of GPU memory. The runner's record: `{"reason": "SIGTERM", "job": "replay", "remaining_pids": [], "gpu_pids": [], "clean": true}`. `nvidia-smi` then showed no compute process, and the replay wrote its own `CANCELLED`.
2. **Restart refused.** The same command exited 1: "cancelled earlier … pass --clear-cancel to resume".
3. **Resume.** With `--clear-cancel`, both markers were archived. The replay skipped the 3 finished cases, whose hashes were checked and unchanged, rendered the other 11, and the analysis jobs ran. Exit 0.

### Results (depth now applies to every integrator)

Errors are mean absolute differences in the policy tensors against the 128/32 development case, on 4 traces × 5 stages × 2 views. That case is not a converged reference, so these numbers measure change, not fidelity.

| Case | Change | Median ms | p95 ms | RGB MAE | Pol MAE |
|---|---|---:|---:|---:|---:|
| development | — | 35.71 | 38.98 | 0 | 0 |
| repeat | none | 35.52 | 38.63 | 0 | 0 |
| historical | 256 px, 64 spp | 158.15 | 183.30 | 0.0218 | 0.00025 |
| samples | 16 spp | 27.54 | 29.40 | 0.0352 | 0.00042 |
| depth4 | depth 4, all integrators | 34.22 | 36.08 | 0.0058 | 0.00004 |
| depth8 | depth 8, all integrators | 35.39 | 38.66 | 0.00004 | 0 |
| fast | fast stack | 12.37 | 13.28 | 0.0038 | 0.0465 |

**Readback and effect** (two states, left view; [readback.json](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/readback.json)):

| Setting | Loaded depth (Stokes / RGB) | RGB MAE vs legacy | Pol MAE vs legacy |
|---|---|---:|---:|
| legacy (0) | 8 / unbounded | 0 | 0 |
| depth 2 | 2 / 2 | 0.035 | 5.7e-4 |
| depth 8 | 8 / 8 | 1.7e-5 | 2e-15 |
| unbounded (−1) | unbounded / unbounded | 0 | 2e-15 |
| 16 spp | 8 / unbounded | 0.035 | 5.8e-4 |
| 256 px | 8 / unbounded | 0.023 | 3.7e-4 |
| analyzer gain 40 | 8 / unbounded | 0 | 0.207 |
| fast, depth 2 | — / 2 | 0.035 vs fast legacy | 1.2e-5 |

All cases read back with zero mismatches. Event subframes, indirect iToF and stereo rectification were also read back from the session (GPU test). Their image effect needs the event, iToF and stereo sensors and was not measured here.

**Findings**

- **Reproducible across code versions.** For every 128 px case, the new run reproduced the first pilot's RGB tensors bit for bit, with code that now has readback and the depth field. Polarization differed by at most 1.5e-8. The 256/64 case differed in 0.02% of pixels, RGB MAE 3e-7, which is negligible against its 0.022 effect.
- **Path depth.** Stokes depth 8 equals unbounded (2e-15), so the legacy polarization depth is converged in these views. RGB depth 8 is within 2e-5 of unbounded. Depth 4 changes RGB (0.0058) and saves 1.5 ms (4%). Depth 2 changes RGB as much as halving spp. Depth below 8 is a fidelity factor, not a useful cost lever, in this scene.
- **Sampling.** 16 spp saves 8.2 ms (23%) and changes RGB more than the combined 256/64 change does. It remains the first cost lever to test against policy success.
- **Fast stack.** 2.9× cheaper; its polarization tensor differs 110× more than at 16 spp. Task effect untested.

### Invalid inputs, missing checkpoints and provenance (GPU host, nothing launched)

| Case | Result | Folder created | GPU processes |
|---|---|---|---|
| `sensor-sim eval --preset reference` | "preset reference requires qualification (reference, P5.1) or an explicit tuple (custom)", exit 1, 0.15 s | No | 0 |
| `--set sensors.max_depth=99` | "sensors.max_depth must be 0 (legacy), -1 (unbounded) or in [1,64]" | No | 0 |
| `--preset fast --version physical` | "--preset fast sets the sensor stack; drop --version" | No | 0 |
| Runner: evaluate with a missing checkpoint (seed9) | "rejected before scheduling: missing checkpoint …" | No | 0 |
| Runner: train job in a measurement plan | "train job in a measurement plan; pass --allow-training" | No | 0 |
| Runner: RQ1 reference checkpoint, main environment | "scene_provenance_mismatch … component=observations fields=implementation,settings expected=55ee72de… actual=f93c24e7…" | No | 0 |
| Same job pinned to the cfbd179 worktree | Passed every gate (dry run; the evaluation itself was not launched) | — | 0 |

Logs: [invalid/](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/invalid/).

### Estimated versus actual cost

| Item | Estimate | Actual | Basis of estimate |
|---|---:|---:|---|
| 14 replay cases, in-job seconds | 70.1 s | 71.2 s (+1.6%) | First pilot's measured per-case seconds |
| Resumed queue (11 replay cases + 2 analysis jobs) | 100 s for the full plan | 62 s | Plan estimates: 85 s replay incl. 15 s startup, 15 s analysis. Analysis took 6.2 s. |

The per-case replay cost predicts reruns within 2%. Queue-level estimates should be scaled by the fraction of jobs left after a resume.

## Reproduce

~~~bash
O=/mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216
B5=$O/visionsim5
uv run python -m scripts.experiments.fidelity_jobs $B5/plan.json $B5/queue              # dry run
uv run python -m scripts.experiments.fidelity_jobs $B5/plan.json $B5/queue --execute    # SIGTERM to cancel; --clear-cancel to resume
uv run python -m scripts.experiments.fidelity_stats $O/control17/runs $O/phase2/frozen $B5/power.json
SENSOR_SIM_REPLAY_BANK=$O/control17/bank uv run pytest tests/test_render_controls.py -m gpu -q
uv run pytest tests/test_fidelity_jobs.py tests/test_fidelity_stats.py tests/test_fidelity_replay.py tests/test_presets.py tests/test_render_controls.py tests/test_registry.py -q
~~~

The first pilot (`$O/visionsim4/raised`, RGB-only depth) stays on scratch for comparison.

## Remaining limits

1. No policy has been evaluated at the new settings. That is P5.4: frozen ACT at 16 spp, depth 4 and the fast stack, run from the cfbd179 worktree through the runner's evaluate kind.
2. `room_colors` is covered by the scene digest, not read back. Readback of the noise constants is moot: they are module constants, not config fields.
3. `reference` stays unavailable until P5.1 picks a converged spp and depth.
4. The runner schedules one job at a time. Multi-GPU training grids stay on `grid.py`.
