# Kitchen1 ACT catch-up, December 17

[Meeting answers](meeting-answers.md) · [Live experiment](phase-5-matched-act.md) · [Progress](progress.md)

## What changed

The [preliminary grid](../kitchen1-push-t-preliminary.md#act-three-training-seeds) used a visible orange and copper T with small start jitter and 30 starts per seed. Physical RGB ACT scored 56/90 (62.2%). The current offset-v4 task varies push direction and offsets, uses two wrist views and tests an ideal backlit target designed to hide the T in RGB. This comparison changes the task, data and optics together. The [raised plastic pilot](implementation-plan.md#evidence-to-preserve) also had low success, so invisibility alone is an incomplete explanation.

The controlled change held the 256 px, 64 spp checkpoints and starts fixed. It changed the evaluation film and sampling together. At 256 px, each policy pixel averaged four noisy camera pixels. At 128 px, each came from a single pixel with half the samples. The tensor shape stayed at 128 × 128. Adjacent RGB differences rose about 2.3 times. Separating resolution from sampling requires further controls.

## Where ACT loses success

I checked 24 archived evaluation and trace pairs covering 3,072 episodes. Each row below uses 128 starts × 2 views × 3 training seeds. Trace seeds matched evaluation order. Final coverage ≥80% agreed with every recorded success flag. Contact means measured force above 0.001 N. Lost means a trial reached the threshold and finished below it.

| Input | Evaluation px/spp | Contact | Reached 80% | Lost | Final success | Final among those reaching 80% |
|---|---|---:|---:|---:|---:|---:|
| RGB | 256/64 | 751 | 100 | 54 | 46 (5.99%) | 46.0% |
| RGB | 128/32 | 740 | 60 | 59 | 1 (0.13%) | 1.7% |
| RGB + polarization | 256/64 | 752 | 233 | 138 | 95 (12.37%) | 40.8% |
| RGB + polarization | 128/32 | 764 | 181 | 147 | 34 (4.43%) | 18.8% |

[Counts](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/retention.json) · [Recount script](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/split128/retention.py) runs from the split128 scratch folder. The denominator of the last column changes by condition. It describes the trajectories and cannot isolate a causal effect on stopping.

Most trials make contact. Many never align, and many lose alignment. For multimodal ACT, 52 fewer trials ever reached the threshold and 9 more lost it, accounting for 61 fewer final successes. Look at lateral correction, overshoot and the eight-action interval between decisions (400 ms at 20 Hz). Keep final success as the primary outcome. A controller that reads simulator coverage would leak privileged information into the policy.

## Review by phase

| Phase | What it established | What deserves another look |
|---|---|---|
| [0, original Stage 0](../12-17-26_experiment.md#stage-0--repository-audit-and-experimental-baseline) | Established the baseline and mapped the path from Isaac physics through wrist sensing, ACT and actions back to physics. The roadmap folds this audit into Phase 1. | Preserve the historical source, assets and checkpoints. Compare scores only within the same task and protocol. |
| [1, audit](phase-1-system-and-parameters.md) | Traced six modalities on both stacks, shared renders, sensor models and backend support. Count grew from 156 to 158 registry entries after depth and RGB variant changes. | Five entries have verified status. Most still need effect tests. The split renderer changed RGB appearance and needs isolated timing. |
| [2, validation](phase-2-baseline-and-validation.md) | Reproduced the paired transfer loss in all 12 cells. Measured latency, checked sensors, compared native RGB and tested the expert. | Original expert scored 114/128 versus the 116/128 gate. Withdrawal scored 128/128 on different starts. Test on a common bank and compare a state-only ACT control. |
| [3, research design](phase-3-research.md) | Selected ACT, paired ablations and random search as baselines. Surveyed policies and tasks. Frontier trial deferred. | The literature search was targeted. The team still needs a minimum acceptable success rate, loss margin and latency deadline. |
| [4, infrastructure](phase-4-experimental-infrastructure.md) | Tested presets, depth readback, replay, cancellation, resume, grouped analysis, Holm correction and power. The 280 replay observations measured image changes and timing. | The pilot supplied no new policy scores. Two frames cannot establish depth convergence. Recompute power with the new paired variance. |

## What to wait for

[Matched training](phase-5-matched-act.md) is exploratory work on P5.4–5. The main comparisons use newly captured 128/32 demonstrations, unchanged physics, fresh weights and matched evaluation. The new renderer changes RGB transport, so a comparison to historical weights cannot isolate retraining alone. Compare 128/16 and 256/64 against matched evaluation within the new renderer. Check pose probes and polarization removal. Pause broad optimization and confirmatory claims until baseline competence and a converged reference are established.
