# ACT baseline review, December 18

[Meeting answers](meeting-answers.md) · [Phase 5](phase-5-matched-act.md) · [Archived diagnostics](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/act-offline-2026-12-18/)

**Decision.** Keep the eight visible appearances. Use four actions as the next candidate and keep eight and two as controls. The strongest result is still exploratory. Wait for the sensor audit and a pinned integrated build before new capture, fitting, evaluation or timing. All numbers below use saved runs from before the audit. The visibility alternatives are geometric calculations on the old trajectories.

## Why the easy result differs

[Preliminary RGB](../kitchen1-push-t-preliminary.md#act-three-training-seeds) had 17, 20 and 19 successes on the same 30 starts, or 56/90. It used a visible T, fixed goal, narrow T jitter (±2 cm and ±0.17 rad), hand behind the T, approach disturbances of up to 4 cm, 50 successful demonstrations and a 256 px film at **32 spp**. The later concealed transfer study used 256/64. Both produce 128 px policy inputs.

The current offset sampler shares a hand start across four push directions. The T starts 105–135 mm along the approach axis from the goal with a 6–13 mm lateral offset and up to 0.12 rad yaw error. The goal changes, the wrist mount and scene differ, and the demonstrations omit the old corrective shoves. The visible study varies color and roughness at 128/32. Changing several factors together prevents attribution to resolution or a software regression. Both protocols score terminal coverage of at least 80%.

[Easy regression](../../../scripts/experiments/easy_act.py) dry-ran eight jobs. Collect 50 training and six held-out demos, train physical RGB at 12,500 updates for seeds 0–2, evaluate synchronously on 10000–10029 with eight actions. Only physical RGB is collected. The checker verifies plan, weights, start order and protocol and resamples shared starts across fixed training seeds. Its interval is for the new score alone. The old counts give a descriptive comparison. A formal regression test needs a prespecified tolerance and paired historical per-start records. Use a clean pinned tree for the grid. After the audit, compare the original task at 256/32 and then 128/32 with separate captures and fits. Next isolate sampler, view and disturbance changes.

## What the saved failures tell us

The withdrawal expert gained 13 successes on paired starts (115 to 128 of 128) using a private simulator coverage trigger at 84%. Both ACT training sets already kept successful demonstrations. At 52 demos and 12,500 updates, the original left RGB policy reached 80% in 85/384 episodes and retained 41. Withdrawal ACT reached it in 68 and retained 30. The paired final difference was −2.86 pp [−6.77, 1.30]. The expert improved reliability. The ACT comparison remains inconclusive. In the withdrawal arm, 25 of 38 lost successes passed 84% before an action, only seven passed it at a replan. A learned controller needs to anticipate braking from images and joint state. It cannot query the expert's trigger. This is evidence for a timing and observability hypothesis, with no causal isolation yet.

### Visible left RGB, 104 withdrawal demonstrations, 25,000 updates

| Actions | Successes by seed, each of 128 | Away / right / toward / left, each of 96 | Reached 80% | Lost by end | Lost with ≥84% at any replan |
|---|---|---|---:|---:|---:|
| 8 | 20 / 21 / 23 | 19 / 15 / 13 / 17 | 105 | 41 | 7 |
| 4 | 27 / 26 / 28 | 13 / 20 / 8 / 40 | 131 | 50 | 19 |
| 2 | 31 / 27 / 33 | 15 / 25 / 8 / 43 | 148 | 57 | 26 |

Four gained 17 successes over eight, with 23 extra leftward successes and a net loss of six across the other three directions. The 95% paired interval for +4.43 pp touches zero. All 50 lost four-action successes ended beyond the goal along the starting push axis, including 23 near misses, 19 labeled overshoots, seven rotation failures and one off-line failure. Of those 50, 31 crossed 84% before an action. More frequent replanning increased arrivals while retention stayed near 61%. At four actions 253/384 never reached 80%. Even perfect retention of existing arrivals would cap success at 34.1%.

The longer run's held-out mean absolute x/y errors fell from 1.75/1.92 mm at 12,500 updates to 1.38/1.39 mm at 25,000. Training errors reached 0.83/0.90 mm. At 25,000 the held-out approach errors were 2.37/2.13 mm versus 0.70/0.88 mm during push. Yaw errors averaged 6.19 versus 4.07 mrad. Test approach corrections alongside earlier braking. Further training gains are plausible. Use separate validation starts for selection and reserve a new test set.

## Camera framing

[Projection code](../../../scripts/experiments/act_framing.py) reconstructs the actual wrist mounts from archived joints, checks the reconstructed pinch point within 0.01 mm, and projects every T and goal-outline vertex at replans. A single vertex outside the square counts as clipping. Early frames cover steps 0–40 below 5% overlap. Counts are episodes with at least one clipped frame, each out of 384. The sets overlap.

| Study | T / goal clipped at reset | Early T / goal | Any replan T / goal |
|---|---|---|---|
| Original left RGB | 0 / 0 | 22 / 101 | 104 / 109 |
| Original right RGB | 0 / 0 | 52 / 101 | 103 / 102 |
| Longer left RGB, four actions | 0 / 0 | 30 / 97 | 59 / 111 |

In the last row 126 episodes clipped either object early, including all 96 away starts and 30 toward starts. Saved display RGB also showed fewer than eight green-dominant pixels in at least one early frame in 87 episodes (74–88 as the channel difference threshold varied from 25 to 45 out of 255). Hand occlusion was visible on inspection. This screen cannot distinguish all causes of missing pixels. Geometry alone cannot establish visibility through the gripper.

At 65° field of view and a lens raised 20 cm in world coordinates with unchanged aim, early clipping fell to 0/384 and any clipping to 5/384 on these same four-action traces. At 65° alone early clipping remained in 102 episodes. These are hypothetical projections. Check physical mounting, projected T size, hand occlusion and target contrast before adoption. Evaluate a fixed overview camera if the wrist cannot maintain both landmarks. Use object masks for reset, approach, contact and near-goal frames on both views. Separate occlusion by the T at success from occlusion by the hand. Never feed masks or simulator poses to ACT.

## Polarization and fusion

On the varied visible T, RGB succeeded 66/768 times and RGB plus polarization 33/768 times (−4.30 pp [−6.90, −1.56]). RGB reached the threshold 148 times and lost 82. The combined policy reached it 124 times and lost 91. The deficit includes both arrival and retention.

[Offline checks](../../../scripts/experiments/act_offline_review.py) read 2,500 held-out frames per view. The three channels are DoLP, signed Q/I and signed U/I. DoLP agreed with the clipped norm of the other two channels within 6 × 10⁻⁸. This cannot detect a sign flip, a Q/U permutation or an orientation convention error. Use known analyzer angles to validate those independently after integration.

Only 0.60% of left pixels and 0.50% of right pixels had DoLP above 10⁻⁵. With seed 0 training statistics the peak absolute normalized U/I was 227 standard deviations on the left and 154 on the right. These are extrema. ACT uses separate ImageNet-initialized ResNet-18 trunks, learned modality and spatial embeddings, then concatenated image tokens in a shared transformer. Adding the second image doubles the visual tokens. In the six combined fits, swapping held-out polarization inputs changed mean absolute x/y commands by 0.28–0.41 mm compared with 9.53–10.58 mm for RGB. This suggests low reliance and a sparse, occasionally extreme input. It does not prove interference. The historical ideal sensor differs from the audited camera and materials.

After the audit, check raw channels and per-channel distributions again. Pair RGB, ordinary fusion, a second branch with shuffled polarization, and a gated residual branch initialized to retain RGB predictions. Separately test bounded scaling of signed Q/I and U/I and omission of redundant DoLP. Freeze the RGB path for the first fusion diagnostic. Match training examples, seeds and total updates, and report inference cost separately. Retain optical concealment as a positive control.

## Timing and inference

[Original ACT](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py) queries at the chunk boundary or every tick with temporal aggregation. [LeRobot ACT](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py) ordinarily refills an empty queue. [LeRobot asynchronous inference](https://huggingface.co/docs/lerobot/main/en/async) can request a plan before depletion. Overlap needs timestamp alignment and a rule for reconciling predictions. [Real-time chunking](https://www.physicalintelligence.company/research/real_time_chunking) conditions generation on the committed prefix for diffusion or flow policies.

[Evaluator](../../../src/sensor_sim/eval/evaluate.py) still runs ACT inference at depletion. Timing schema 2 starts the blocking timer before packet capture, including synchronous sensing and preprocessing. Previous stall records omitted that work. Report full observations per wall second over the loop, snapshot service, age from sensor kickoff to policy consumption and enqueue, and the residual wait with no actions. Stream completions include unused observations. History-only partial updates are excluded. Startup has no prior deadline. Later enqueues are compared to the preceding enqueue plus the actual execution horizon divided by 20 Hz. Report misses and lateness separately from legacy 50 ms stall flags. These are local simulator cadence checks including physics, not a paced hardware deadline. Keep the stall metric with prefetch to detect queue underruns. Prefetch with two actions remaining gives 100 ms of lead even when the full horizon is 200 ms.

## Phase 5 and optimization readiness

1. **Priority 1, baseline.** Pin the audited stack. Smoke-test the easy regression and framing first. Preserve varied appearances. Replicate eight, four and two actions on both views with fixed weights. Separate framing and approach corrections from the stopping intervention. Test slower final pushes, perturbed recovery demonstrations and temporal aggregation one at a time. Screen 104 and 208 demonstrations at 25k and 50k updates, then expand to 416 or 100k only if validation improves. Compare at fixed updates and fixed passes. Keep evaluation starts independent of fitting and selection. A proposed first milestone is 50% overall on fresh starts with a positive lower bound for gain versus the matched baseline, consistent seed gains and no direction or view collapse. Agree on a subgroup floor before confirmation. The team has not adopted these thresholds.
2. **Priority 2, reference and measurement.** Requalify the sensors and timing, establish a converged high-sample reference, isolate individual factors and interactions, then compare frozen sensitivity and selective retraining. Require complete, provenance-checked paired records, fixed starts across conditions, multiple training seeds and views, independent replication, and enough paired quartets for the agreed margin. Re-estimate power from matched outcomes. Use grouped intervals, separate seed variation and Holm adjustment for confirmatory families. Keep success, modality error, cost and latency on the same pinned configuration.
3. **Priority 3, selection.** Validate each factor by domain, compatibility, actual renderer readback, repeated controlled effects and modality error against the reference. Five entries have verified implementation status. Only film size, spp and stack are in the 36-combination pre-constraint search grid. Depth needs reference calibration and near clip is outside the active search. Begin with feasible ablations and random or space-filling search. Use constrained Bayesian optimization when evaluations are costly, measurements can resolve the chosen margin, constraints are frozen and enough legal settings remain to justify it. Require better feasible cost under equal GPU-hours than random search. Confirm on unseen starts, materials and contexts. Finish with realistic delays, fixed budgets and a record of remaining limits.

## Rebuild

From the repository root with P set to the preserved diverse18 campaign. The last command only previews the grid. Use --execute after audit integration and --verify for existing outputs.

~~~bash
uv run python scripts/experiments/act_offline_review.py "$P"
uv run python scripts/experiments/act_framing.py "$P"
uv run python scripts/experiments/easy_act.py "$P/priority-one/easy"
~~~
