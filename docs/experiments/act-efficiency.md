# ACT capture, restart and device checks

Use a separate run directory for each capture plan. Grid and follow-up drivers require matching training and evaluation identities before they reuse new ACT outputs. Keep the original run directory for historical summaries and inference. Select a fresh directory for training after changing the code, recipe, sensor model, demonstration split or pretrained weights.

## Collect the streams shared by several policies

The default collects both stacks and every stream. For physical RGB and RGB plus polarization on shared demonstrations, pass the following overrides to collection. Use the same selection for the held-out split.

```bash
uv run sensor-sim collect --config configs/experiments/push-t-kitchen1-rq1-act.yaml \
  --run-dir "$RUN" --set 'collect.versions=[physical]' \
  --set 'collect.conditions=[s0_rgb,stokes]'
```

The union of the listed conditions applies to **each** selected stack. The first condition times the untrained policy during collection. The scripted expert still controls the arm. The timing policy uses physical observations if available. A smaller timing policy changes that part of the runtime, so compare sensor time separately. A grid must include all planned training conditions in this union. Select only ACT with `--policies act`, and match `--versions` and `--conditions` to the collection plan.

| Consumer | Required capture | Consequence for reuse |
|---|---|---|
| All current policies | Center RGB and robot state | RGB is always stored even if an evaluation later masks RGB |
| Polarization or stokes | Center RGB and, on the physical stack, a Stokes film | Fast polarization derives from the center render |
| Stereo | Two shifted RGB films | Keep left and right arrays together |
| iToF | Center render with depth and auxiliary channels | The two stacks use different encoders |
| Events | Separately seeded intensity renders at every control step | Reset the temporal state each episode. Store counts and padded event packets |
| IMU | Physics pose history | Reset episode bias and noise. No camera render is added |
| Offline probes | The model's frame keys for each split | Missing input is an error before optimization, regardless of dropout |
| Dataset report | Available arrays | Cross-stack gaps require both products. The full online diagnostics require all streams |
| Replay and optical screening | Poses, scene and render settings | Rerender omitted films or use full capture for full-stack diagnostics |

The schema 1 capture block in collect_summary.json records versions, requested conditions, resolved streams, render films, derived keys and actual arrays. Legacy full archives remain readable. Selection participates in the partial collection cache. A changed selection requires a new run. Sensor model provenance and tensor layout remain separate from selection.

Compare a full reference, a full repeat and one or more subsets with the following command. Each input is an episodes/kitchen1 directory. The program requires identical trajectories and checks each shared array against the maximum and mean absolute differences between full runs. A nonzero repeat difference is a diagnostic threshold for this pilot only. Inspect its cause before changing defaults.

```bash
uv run python scripts/experiments/compare_capture.py "$OUT" "$REF" "$REPEAT" "$SUBSET"
```

## Interrupt and restart

Set `train.save_every` to a positive step count before training. The default of zero disables restart saves. Each nonfinal save publishes a single restart.pt by same-directory replacement after a complete optimizer update. It contains the training identity, step, model, optimizer, scheduler, sampler, RNG states and pending log window. ACT currently uses no gradient scaler. The newest boundary is independent of the keep_last setting for inference snapshots. Allow space for optimizer tensors and a temporary copy.

Use the original training command with `--set train.resume=true` to resume an interrupted cell. The grid and polarizing follow-up detect the restart file. ACT writes the live log under .training and publishes the complete directory as final by rename. Completed cells use final metrics and hashes. Missing, incompatible or corrupt state must be investigated before retrying. Use the same device configuration. CPU replay tests establish reproducibility on CPU. GPU kernels can introduce variation.

The grid accepts `--max-jobs-per-gpu 1` or `2` and also checks RAM, CPU slots and device capacity. The grid writes per-job logs and grid/state.json. The serial polarizing driver writes jobs/*.log and jobs/*.json. Both drivers claim experiment.lock on the run directory. The serial driver passes its lock to its child so a surviving child retains ownership. The grid can adopt a surviving job when its command matches. Check for surviving children before restarting.

## Compare ACT inference devices

The evaluation default is CPU. Use `--set eval.device=cuda` in a separate output directory for CUDA. Both paths return actions to host memory. Use an idle GPU for the paired benchmark. The checkpoint argument is the final directory of the physical RGB kitchen1 ACT seed 0 model. The demos argument is a collected episodes/kitchen1 directory with physical RGB. The output directory must be new.

```bash
OMP_NUM_THREADS=1 uv run python scripts/experiments/act_efficiency.py \
  configs/experiments/push-t-kitchen1-rq1-act.yaml "$CHECKPOINT" "$DEMOS" "$OUTPUT"
```

The fixed-input comparison warms up for 10 calls and repeats the same 100 frames on each device. It includes input and action transfers and synchronizes CUDA. Each timed rollout trial runs the same CPU and CUDA evaluations, in the order serial, concurrent, concurrent, serial. Throughput includes startup. Trial results include per-start success and coverage. Use snapshot_to_action for the sum of snapshot age at consumption and prediction time. It includes rendering. The replan stall timer starts after synchronous rendering. Sync mode pauses simulated physics during rendering. A policy call below 50 ms alone cannot establish real-time operation.

## Kitchen1 pilot decisions, 2026-12-16 HST

Five scripted demos at 32 spp took 496–498 s for full capture, 84–87 s for physical RGB, 131–135 s for dual RGB and 165–169 s for physical RGB with polarization. The RGB subsets passed the repeat comparison twice. Polarization exceeded the mean difference limit in both repeats. The renderer now denoises beauty RGB separately and keeps all Stokes channels raw. Two new subset confirmations passed the five-full-run variation limits capped at the original thresholds. One development run still exceeded the new limits. Recollect demos and train matching checkpoints when changing observation revisions. Use full capture for scientific comparisons and restrict selective capture to explicit development runs.

On a single RTX 5080, two concurrent physical RGB evaluations completed 758–763 episodes/h. One worker completed 423–426 episodes/h. Each trial paired one CPU policy with one CUDA policy on the same five starts. For offline runs with this workload, explicitly pass `--max-jobs-per-gpu 2`. Pass `--max-jobs-per-gpu 1` for latency measurements and unmeasured workloads. The existing grid limit can be higher. The measurements cover neither concurrent training nor other sensor mixes.

Keep the CPU device as the reference. CUDA reduced median prediction time on fixed inputs from 20.69 to 2.03 ms. One rollout changed its success label across devices and between repeats on the same device. Keep the device fixed within a comparison and record it with the scores.
