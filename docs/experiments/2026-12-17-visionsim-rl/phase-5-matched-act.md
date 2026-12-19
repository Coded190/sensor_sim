# Phase 5 review and matched ACT run

December 17, 2026 HST · [Meeting answers](meeting-answers.md) · [Progress](progress.md) · [Plan](implementation-plan.md) · [Evidence](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/)

## Why train again

The previous agent completed a Phase 4 measurement pilot and planned Phase 5 sample sizes. The scratch name visionsim5 refers to that pilot. There was no matched Phase 5 result. Recomputing the archived transfer analysis reproduced the paired outcomes and power table. Each column has 768 episodes per condition on 32 shared quartets across two views and three seeds.

| 256/64 training | 256/64 evaluation | 128/32 evaluation | Paired change, pp (95% interval) |
|---|---:|---:|---:|
| RGB | 46 (5.99%) | 1 (0.13%) | −5.86 [−8.46, −3.65] |
| RGB + polarization | 95 (12.37%) | 34 (4.43%) | −7.94 [−10.94, −5.08] |

The mismatch hurt performance. Low success already existed under matched high resolution. Film size, averaging and sampling changed together. The new RGB renderer also changes appearance. Compare new fits within the new renderer. A causal estimate of the benefit of retraining alone would require holding transport fixed across training arms. Keep the archived transfer test intact.

## Renderer and Phase 4 review

Loaded RGB, right eye and fast scenes use cuda_ad_rgb. Physical Stokes uses cuda_ad_spectral_polarized. Fast polarization uses normals. IMU requires no camera. Templates can still initialize the spectral module. The loaded integrator controls actual tracing. Per-frame global variant switches added about 50 ms per round trip in a local check. Direct dispatch avoids these switches. A lock serializes backend calls, so remeasure parallel stereo before assuming a benefit.

| Raised plastic replay, warm median ms | Previous | Split |
|---|---:|---:|
| Physical 128/32 | 35.71 | 39.31 |
| Repeat | 35.52 | 39.64 |
| Fast 128/32 | 12.37 | 9.43 |
| Physical 128/16 | 27.54 | 32.08 |
| Physical 256/64 | 158.15 | 143.25 |

Four traces × five stages × two views per case. The CPU suite overlapped this replay. Repeat under isolated load before drawing speed conclusions. Physical 128/32 RGB tensor MAE against the old pilot was 0.02454. Polarization MAE was below 1e−12. The new paired reset screen passed 256/256 with exact RGB equality and at least 40 pixels above a 0.3 polarization vector difference. This coded target hides T geometry in RGB by construction. It cannot demonstrate natural material invisibility or guarantee visibility through gripper occlusion.

- The earlier claim of bitwise equality across all 128 px cases was too broad. The two old pilots differed in fast RGB and depth 4 changed Stokes by design. Depth 8 agreement on two frames cannot establish P5.1 convergence. Five-seed convergence and modality tolerances remain open.
- The 4 spp moving-plane event test initially missed its threshold after RGB conversion. Denoising replicated luminance reduced error from 0.02017 raw to 0.01001 at the test seed. Some additional seeds missed a 50% reduction. Validate event rates across motion, lighting and temporal sampling before policy claims.
- Fixed preset collection stack selection, directory content and checkpoint replacement checks on resume, declared input drift, archived evaluation labels and the Holm family threshold (one-sided 0.025). Old transfer decisions were unchanged. The job runner accepts arbitrary commands and requires trusted plans. Its declared checkpoint is separate from the command's actual run directory. The matched run verifies actual records and weights after execution.
- The 128-start power estimate assumed one comparison, zero true change and historical dispersion. A 5 pp margin could permit losing most historical RGB successes. Do not promote a configuration near zero success. Agree on an absolute floor, margin and deadline, then size independent confirmation. The goal still predicts push direction. Test a state-only policy before attributing gains to vision.

## Completed matched campaign

The campaign finished on December 18 at 02:56 HST. [Matched results and follow-ups](meeting-answers.md#december-18-decision-and-results) supersede the launch notes below.

## Visible training and stopping follow-ups

[Paired results and interpretation](meeting-answers.md#visible-t-results) · [Machine-readable scores, failures and curves](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/visible-t-2026-12-18/visible-results.json)

The separate follow-ups finished on December 18 at 12:48 HST. Verified 27 fits and 45 evaluations, plus the six matched eight-action evaluations reused for the frozen horizon comparison. The 17 cells total 6,528 episode records including those reused trials. The fastest replanning setting was selected for a visible follow-up after the concealed screen. Treat the comparisons as exploratory.

Rebuild the summary from the archived runs with the project Python environment. The first argument below is the diverse18 scratch directory. The report reads existing artifacts only.

```bash
O=/mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216
uv run python scripts/experiments/act_followup_report.py "$O/diverse18" primary stopping fixed withdraw horizons
```

## Original launch record

The new service started capture at 23:17 HST. It replays the same checksum-pinned physics packets and exact expert actions through the new sensors. It checks the bank identity except for the intentionally changed observation hash. It records new scene and sensor fingerprints. Each view has 52 training, 8 validation and 20 held-out episodes. Capture audits both views and all three splits before fitting. No resumed pilot weights. The original expert achieved 114/128. The withdrawal expert used a different bank and was excluded to keep trajectories fixed.

The driver schedules 12 ACT fits at 128 px and 32 spp, 12,500 steps × batch 8 with ImageNet stems, no dropout, two views, seeds 0–2, RGB or RGB plus polarization. Each checkpoint has 128 paired starts at 128/32, 128/16 and 256/64. It also schedules isolated latency checks, pose probes and polarization removal. Fast-stack transfer is incompatible with the retarder control. Use the raised target for that separate question. This is exploratory P5.4–5. P5.1–3 and P5.6–10 remain open.

Scratch root is /mnt/scratch/cmoore/sensor-sim/runs/rq1-p1-20261216/split128. Check systemctl --user status visionsim-split128 and wave.log. See runs/verified.json, runs/parallel.json, results.json, latency.json, power.json when estimable, probes/ and diagnostics.json as they land. Pose and failure checks use whole episodes. Diagnostic counts overlap. Preserve src and the config until completion. The service uses the recorded control17 helpers. The uv launcher created a separate snap scope. Stopping the driver unit alone may leave workers running. Check the process tree and GPU before any restart. Earlier canceled services remain excluded.

Validation included 500 CPU tests, 20 GPU tests, a subsequent mixed-variant GPU test covering all four scenes, 33 targeted tests after review fixes, lint, typecheck, patch checks and the Isaac smoke test. Historical slide timings refer to the old renderer.

## Scheduling check, 23:35 HST

The first two training archives took 508.54 s and 502.38 s including audits. Each contains 6,500 frames. The two action and state trace hashes match. A second capture process took the right held-out split in a separate directory. It publishes by directory rename only after audit. The main process compares the held-out trace hashes before training.

A dry run of the scheduler admitted one fit plus three evaluations after the first checkpoint (11,800 MiB estimated), then three removal evaluations plus two pose probes in the diagnostic phase (14,100 MiB estimated). The scheduler budget is 14,600 MiB on the single RTX 5080. Timing runs stay isolated. These are concurrency limits. Actual throughput and peak memory remain to be measured. See parallel_capture.py, parallel_checks.py and after.py in the evidence folder.
