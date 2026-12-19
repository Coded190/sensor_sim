# Phase 1 — System audit and parameter inventory

[December 17 meeting answers and open items](meeting-answers.md)

**Created** December 17, 2026 HST · **Updated** December 17, 2026 15:10 HST  
**Branch** main at 041a932 (21 commits ahead of origin/main, not pushed); checks below ran at f0da862, which differs only in AGENTS.md  
**Depends on** [implementation plan](implementation-plan.md), [original specification](../12-17-26_experiment.md)  
**Evidence** under /mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/ (SENSOR_SIM_RESULTS_DIR is not set; see I-09): baseline/p1.1/ and parameter-inventory/

| Task | Status | Evidence |
|---|---|---|
| P1.1 Establish the development baseline | Verified | [P1.1](#p11--development-baseline); baseline/p1.1/environment.json, reference-digests.jsonl, resolved-configs/, tests/ |
| P1.2 Trace the complete pipeline | Verified | [P1.2](#p12--pipeline-trace); smoke log of snapshot isaac-2000 (baseline/p1.1/tests/smoke.log) |
| P1.3 Audit both implementations of all six sensors | Verified for tracing; cost columns partly measured | [P1.3](#p13--sensor-implementation-audit) |
| P1.4 Build the rendering registry | Verified | configs/registry/rendering_parameters.yaml (67 entries); parameter-inventory/rendering_parameters.csv |
| P1.5 Build the sensor registry | Verified | configs/registry/sensor_parameters.yaml (89 entries); parameter-inventory/sensor-*.csv |
| P1.6 Construct the backend capability matrix | Verified with documented gaps | configs/registry/backend_capabilities.yaml; parameter-inventory/mitsuba-capabilities.json |
| P1.7 Select a tractable initial search space | Verified | configs/registry/search_space.yaml; parameter-inventory/summary.md |

"Verified" for a task means its deliverable exists, validates and links evidence. It does not mean the registry entries are verified: 4 of 156 are.

**Exit gate.** All six sensors and all twelve fast and physical paths are traced to code (P1.3). Five backend families are documented (P1.6). The registries validate against the running code (`pytest tests/test_registry.py`). Every active parameter names its source; 50 defaults (17 config fields, 33 module constants) are checked against the running code on every test run. Historical configs keep their resolved settings (test_every_config_pins_its_render_settings). Unresolved gaps are in the [issue register](#issue-register).

## P1.1 — Development baseline

### State at 13:16 HST, before any change

Measured with the read-only commands in the plan's handoff section.

| Worktree | Branch | Commit | Working tree |
|---|---|---|---|
| sensor_sim | main | 357eddc, equal to origin/main | 8 modified and 5 untracked paths (the researcher's edits) |
| sensor_sim-rq1-phase1 | rq1-phase1 | 0953e92 | Clean |
| sensor_sim-kitchen17 | kitchen17 | 9a923b3 | Clean |
| sensor_sim-default128 | default128 | cfbd179 | Clean |
| sensor_sim-wrist17 | wrist17 | 0f51c66 | Clean |
| sensor_sim-layout5-run | detached | e60cca9 | Clean |
| /tmp/sensor_sim-team-report | detached | e60cca9 | 7 modified, 1 untracked; profiling edits that differ from main's (I-06) |

- **GPU** One RTX 5080, 16,303 MiB. Only Xorg and gnome-shell held memory (105 MiB). No compute process.
- **Scheduled work** No crontab, no tmux server, only system timers. One user unit matched k17-*: k17-wrist.service, failed at 07:58:48 HST after 5.9 s (I-05). The fresh 128/32 campaign is canceled (Y/fresh-canceled.txt) and was not restarted.

### Branch comparison

All four branches descended from main 357eddc. None was behind main.

~~~text
main 357eddc
 └─ rq1-phase1 0953e92   (+13: RQ1 sampler, raised T, controls, delay/outage rollouts, pose probes, job runner)
     └─ 99a2218          (+1: goal/target poses, polarizing films, analyzer, wrist film control)
         ├─ kitchen17 9a923b3   (+1: scripts/experiments/wrist_replay.py only)
         │   └─ default128 cfbd179   (+1: 128 px / 32 spp default, eval render targets, capture-to-action timing)
         └─ wrist17 0f51c66     (+1: opt-in Stokes saving, event subframes, indirect iToF, stereo rectification)
~~~

| Commit range | ACT and training | Sensors | Profiling and timing | Evaluation | Scene provenance |
|---|---|---|---|---|---|
| main..0953e92 (13) | Job runner, parallel evaluation, seeded controls | Wrist camera placement, capture limited to read streams | — | Delay and outage rollouts, pose probes, goal-leak test | Adds sampler, raised-T and development-start fields |
| 99a2218 | training/jobs.py path fix | analyzer.py, film_control.py, Mitsuba backend and wrist | — | Rollout and evaluate changes | Adds analyzer.py to the observation digest |
| 9a923b3 | — | — | — | — | — |
| cfbd179 | evaluation_view() in job verification | film_px default 512 → 128 | capture_to_action_s per replan | eval.target_film_px, eval.target_spp | Unchanged |
| 0f51c66 | — | measurements.py, stream.py, new temporal.py, Mitsuba backend and wrist | — | — | Adds temporal.py and four sensor settings to the observation digest |

default128 required kitchen17, which required 99a2218 and rq1-phase1. wrist17 required 99a2218 only and overlapped default128 in two adjacent lines of SensorConfig.

### Integration into main

First tested in an isolated integration worktree, then merged into main at the researcher's request (15:00 HST): "merge the branches into main and remove the branches", using 128 px / 32 spp.

| Step | Commit | CPU suite |
|---|---|---|
| Baseline main | 357eddc | 396 passed, 16 deselected, 78 s |
| Fast-forward rq1-phase1 | 0953e92 | 448 passed |
| Fast-forward kitchen17 | 9a923b3 | 453 passed |
| Fast-forward default128 | cfbd179 | 454 passed |
| Pin render settings in every config | 048fe63 | 455 passed |
| Add environment manifest script | b3c3742 | Ruff clean |
| Merge wrist17 (conflict in SensorConfig resolved: film_px 128 plus the four wrist17 options) | b276482 | 458 passed, Ruff and Pyright clean |
| Add parameter registries | f0da862 | 472 passed, Ruff and Pyright clean |

The researcher's uncommitted edits were stashed before the merge and restored after it; a copy of the original diff is baseline/p1.1/main-uncommitted-357eddc.patch. Two files conflicted on restore:

- **verify_run.py** The committed review-camera change is a superset of the uncommitted one, so the committed side was kept. The uncommitted `preload=none` changes were restored.
- **place-t-profile.yaml** The uncommitted film_px 256 pin was kept, as the researcher's newer intent. tests/test_config.py's pin table entry for that file was changed to 256 in the working tree, also uncommitted, so the suite passes on the working tree (459 passed). The committed value stays 512, the value of the published profile run.

Branches rq1-phase1, kitchen17, default128, wrist17 and integrate17 and their five worktrees were removed with `git branch -d`, which refuses unmerged branches. Every commit stays reachable from main. The worktrees held only tracked files plus .venv and .env symlinks. To recreate one, for example for P2.1: `git worktree add --detach ../sensor_sim-cfbd179 cfbd179` and symlink .venv and .env as before.

**Effect on existing checkpoints.** wrist17 edits four files and adds temporal.py and four settings to the observation digest. Recomputed reference digests (baseline/p1.1/reference-digests.jsonl):

| Source | scene_sha256 (both cells) | observations_sha256 (both cells) |
|---|---|---|
| kitchen17 9a923b3 | match | match f93c24e7… |
| default128 cfbd179 | match | match |
| wrist17 0f51c66 | match | 50c572e4… |
| main f0da862 | match | **50c572e4…, mismatch** |

Main therefore refuses frozen evaluation of the 48 reference checkpoints with scene_provenance_mismatch. This is correct provenance behaviour, not a defect to weaken. P2.1 must run from a detached worktree at cfbd179 (I-17).

### 128 / 32 reconciliation

film_px is not part of checkpoint_key (I-04), so a changed default silently changes what an unpinned config renders. Each config was resolved with each branch's own source (resolved-configs/):

| Config | Before film / spp | After film / spp | Pinned in file |
|---|---|---|---|
| kitchen1-control.yaml | — (new in cfbd179) | 128 / 32 | Already |
| kitchen1-directional.yaml | 256 / 32 | 256 / 32 | Already |
| kitchen1-raised.yaml (historical reference) | 256 / 64 | 256 / 64 | Already |
| place-t-profile.yaml | 512 / 32 | 512 / 32 committed (256 in the uncommitted working tree) | **Added film_px: 512** |
| place-t-sensor-comparison.yaml | 512 / 32 | 512 / 32 | **Added film_px: 512** |
| push-t-kitchen1-prelim.yaml | 256 / 32 | 256 / 32 | Already |
| push-t-kitchen1-rq1-act.yaml | 256 / 32 | 256 / 32 | Already |
| smoke.yaml | 512 / 1 | 128 / 1 | **Added film_px: 128** (intended) |
| Defaults | 512 / 32 | **128 / 32** | Development default |

512 is the historical value for both place-t configs: at cef9636 the backend hard-coded WRIST_WIDTH = 512, and film_px was introduced on December 11 (9a221af) with default 512.

### Environment manifest

Regenerate with `uv run python scripts/experiments/env_manifest.py OUT.json --worktrees`; recorded copy baseline/p1.1/environment.json.

| Item | Value |
|---|---|
| Host, OS | cirplab-speckle, Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic |
| CPU, memory | AMD Ryzen 7 9850X3D, 8 cores / 16 threads, 123.4 GiB |
| GPU | 1 × RTX 5080, 16,303 MiB, compute capability 12.0, driver 580.178.04, CUDA driver 13.0 |
| Project env | Python 3.12.3, uv 0.13.15, torch 2.15.0+cu132, numpy 2.5.4, scipy 1.18.1 |
| Mitsuba, Dr.Jit | 3.9.1 editable build of third_party/mitsuba3 (upstream 478e193a plus three patches), Dr.Jit 1.5.0 |
| VisionSIM | 0.2.0 editable from third_party/visionsim (upstream eda2b4bb plus two patches) |
| Isaac | Isaac Sim 5.1.0.0, Isaac Lab 2.3.0, Python 3.11.16, torch 2.7.0+cu128 (SENSOR_SIM_ISAAC_VENV) |
| LeRobot | 0.5.2, torch 2.10.0. Not used by ACT-only work. |
| Blender | 4.5.9 LTS in tools/; Cycles sees the RTX 5080 through OptiX and CUDA |
| Scene, robot | kitchen1 (blender_layout); reference scene digests a62420c9… (left), eabfab1c… (right); Panda URDF sha256 ad9f5298… |
| Policy, seeds | Corrected ACT, ImageNet-pretrained ResNet-18 stems; training seeds 0, 1, 2; evaluation starts 70000–70127 |

### Baseline configuration

| Use | Config and overrides | Film / spp | Status |
|---|---|---|---|
| Historical reference (48/48 jobs) | kitchen1-raised.yaml with task.sampler=kitchen1-offset-v4, sensors.challenge=retarder-control-{left,right}, policy.condition={s0_rgb,stokes}, policy.options.modality_dropout={0.0,0.3}, train.seed={0,1,2} | 256 / 64 | Reproduces both digests at cfbd179; not on main (I-17) |
| Frozen 128/32 evaluation of the reference | Same, plus eval.target_film_px=128 eval.target_spp=32 | 256 / 64 source, 128 / 32 target | P2.1, from cfbd179 |
| Development default | kitchen1-control.yaml, or any config without film_px and spp | 128 / 32 | Pinned |

### Checks

| Check | Source | Result |
|---|---|---|
| CPU suite | main f0da862, committed tree | 472 passed, 16 deselected |
| CPU suite | integration branch b3c3742 | 455 passed |
| GPU suite (`-m gpu`) | b3c3742 | 13 passed, 11 s |
| Isaac, Blender, data (`-m "isaac or blender or data"`) | b3c3742 | 3 passed, 0 skipped, 230 s |
| Smoke (`sensor-sim smoke --config configs/smoke.yaml --scenes kitchen1`) | b3c3742 | Exit 0; 80 steps; ready=1, view_matched=1; run folder /mnt/scratch/cmoore/sensor-sim/runs/smoke/20261217-232930-b3c3742 |
| Ruff, Pyright, check-patches | main f0da862 | Clean, 0 errors, exit 0 |
| Reference digests | each source above | As tabled |

Not rerun on main after the wrist17 merge: the GPU, hardware and smoke checks (run on b3c3742, which lacks only wrist17's opt-in options and the registry). No trajectory re-render was repeated; the historical check (six archives matching their trajectory hashes) remains the reproduction evidence.

## P1.2 — Pipeline trace

### Closed loop

~~~mermaid
flowchart LR
  S[Scene bundle<br/>data/scenes/kitchen1] -->|PLY + manifest| M[Mitsuba scene dicts<br/>scene_dict.build_scene_dict]
  S -->|USD export| I[Isaac PhysX<br/>sim/isaac/backend.py]
  I -->|packet: state 8, hand_pose 4x4,<br/>pose_history 25x4x4, T pose,<br/>mitsuba_snapshot| F[freeze_packet<br/>deep copy]
  F --> J[grab_jobs<br/>up to 9 renders]
  M --> J
  J -->|films HxWxC float32, GPU to NumPy| P[finalize_pair<br/>measurements.py]
  P -->|physical| V[VisionSIM iToF, v2e,<br/>emulate_imu; CameraNoise]
  P -->|fast| A[analytic models<br/>methods.py, polarization.py]
  V --> L[_stamp_policy<br/>box average to 128x128]
  A --> L
  L -->|policy dict| H[ACT observation_batch<br/>History n_obs_steps=1]
  H -->|standardized tensors, CUDA| N[ACT predict_action_chunk<br/>8 x 5 actions]
  N -->|CPU float32| Q[action queue<br/>clip_policy_action]
  Q -->|one action per 50 ms| I
~~~

| Transition | Callable | Input → output | Frame, units | Shape, dtype, device | Timing, synchronization, copies | Tests |
|---|---|---|---|---|---|---|
| Scene to renderer | scene_dict.build_scene_dict, MitsubaWrist.__init__ | bundle PLY and room_scene_manifest.json → four Mitsuba scene dicts (Stokes, RGB, RGB right eye, fast RGB) | World, metres; USD row-vector matrices converted (usd_matrix_to_mitsuba) | Meshes on the GPU after load | Once per session; graph reuse records each kernel on first render | test_render, test_scene_* |
| Scene to physics | sim/isaac/backend.py | Same room through Isaac's USD stage; Isaac renderer off (_kit_args) | World, metres | — | Once per session | isaac marker tests, smoke |
| Physics step | IsaacBackend.step | action (5,) float32 → 25 PhysX ticks at 500 Hz | Hand target relative to the pinch point, metres; yaw rad; gripper 0–1 | CPU | 50 ms simulated; hand move limited to 5 cm free, 1 cm near the T per step | test_closed_loop |
| State extraction | IsaacBackend.packet | joints → forward kinematics → packet | Hand pose 4x4 world; state = 7 joints + finger (rad, m) | state (8,), pose_history (25, 4, 4) float64, CPU | After every step; pose history reset per step | test_robot |
| Snapshot freeze | measurements.freeze_packet | packet → deep copy | — | CPU | Prevents later steps mutating an in-flight snapshot | test_stream_timeline |
| Scene update | wrist.MitsubaWrist.__call__ → backend.apply_snapshot | link matrices, T matrix, wrist camera → Mitsuba parameters | Camera origin, target, up in world metres; fov 77.3 deg | Mitsuba traverse on GPU | Once per render call (span apply_snapshot) | test_render |
| Render | backend.render_rgb_products, render_wrist_products | scene + spp + seed → films | Linear radiance; distance AOV metres from the lens | Stokes film (H, W, 15) or RGB + AOVs, float32 → NumPy copy | Synchronous per camera; seeds per physics step and eye | gpu tests |
| Sensor models | finalize_pair, measurements_from_products, fast_from_products | films + pose history → physical and fast measurements | See P1.3 | NumPy float64/float32, CPU | Same snapshot_id and wrist view for both stacks (require_same_view) | test_sensors, test_camera_noise, test_event_noise |
| Normalization to policy layout | _stamp_policy, policy_inputs | measurements → policy dict: images (C, 128, 128) per modality, stereo_right, imu (6,), event_packet (4096, 4) | Linear radiance, ratios, log counts | float32, CPU | Box average on integer-multiple films | test_contracts, test_encoders |
| Encoders and history | SensorPolicy.observation_batch, inputs | policy dict → standardized (1, 1, ...) tensors | Training-set mean and std per channel | torch float32 → CUDA (to_model_device) | One observation step (n_obs_steps 1) | test_encoders |
| Inference | ACT.predict_action_chunk | tokens → 8 actions × 5 | Unnormalized with training statistics | CUDA → CPU float32 | Once per 8 control steps (2.5 Hz) | test_studies, smoke |
| Action conversion | clip_policy_action | (5,) → yaw clipped to ±0.05 rad, gripper to [0, 1] | — | CPU float32 | Queue plays one per step | test_closed_loop |

Collection (`collect_episode`) uses the same path with the scripted expert driving and its action stored as the label. Training reads stored policy tensors and never renders. Evaluation (`eval/evaluate.py`) runs the loop in sync mode (measure every step before physics advances) or stream mode (renders behind the arm, newest finished snapshot). Replay and profiling (`eval/profile.py`) re-render stored packets through the same `SensorSession`. Scene generation and conversion (Blender export, `sensor-sim scenes light`) run offline and write the bundle and lighting.json.

### One observation end to end

Snapshot isaac-2000 of the smoke run (b3c3742, kitchen1, 128 px, 1 spp; baseline/p1.1/tests/smoke.log lines 11167–11289). Times are single measurements at 1 spp and say nothing about 32 spp cost.

| Step | Event | Value |
|---|---|---|
| Physics step 2000 closes | closed_loop_step | action (0.0031, 0.0198, 0.0007, −0.0108, 0); T moved 3.7 mm |
| Snapshot frozen, 9 jobs queued | stream_start | versions fast, physical |
| Physical renders | sensor_render | polarization 24.9 ms; rgb 9.6 ms; stereo_left 8.4 ms; stereo_right 8.5 ms; events 9.0 ms |
| Fast renders | sensor_render | fast_rgb 11.1 ms; fast_stereo_left 10.4 ms; fast_stereo_right 9.8 ms; fast_events 10.6 ms |
| Physical encode | sensor_measure | RGB mitsuba_path_rgb_noisy; iToF taps 4 × 128 × 128; 1080 v2e events |
| Policy tensors | policy_observation | rgb, polarization, stereo, itof, events; IMU norm 9.80 m/s² (at rest, gravity convention holds) |
| Same view check | same_view | camera origin (−2.335, 0.165, 0.058) m |
| Clocks | sensor_clock | render 60.3 ms; fast 45.6 ms; physical 74.7 ms |
| Delivery | smoke_stream | age 122.6 ms; replan stall 122.5 ms |

## P1.3 — Sensor implementation audit

Every film comes from Mitsuba; Isaac supplies only poses. VisionSIM is invoked for physical iToF, events and IMU, and for nothing else. The table follows the Stage 0.3 columns. Detailed per-sensor forward models, parameters and open issues are in [docs/sensors.md](../../sensors.md) and the registries.

| Modality | Fast | Physical | Shared operations | Physical effects added | Omitted in both | Backend | Expected cost difference | Measured (smoke, 1 spp, 128 px, one snapshot) | Source | Validation status |
|---|---|---|---|---|---|---|---|---|---|---|
| RGB | `path_rgb`: clean path-traced film | `mitsuba_path_rgb_noisy`: same film through CameraNoise | Same scene, spp and seed; separate render calls (`rgb`, `fast_rgb`) | Shot and read noise, saturation, 10-bit ADC, per-episode exposure | Bayer, gamma, white balance, lens effects, motion blur | Mitsuba | Equal render; physical adds a few ms of noise | 9.6 vs 11.1 ms render | measurements.py measurements_from_products, camera_noise.py | Implemented; response curves pending (P2.6) |
| Stereo | `path_stereo_pair` | `mitsuba_stereo_pair_noisy` | Two renders 18 mm apart, 35 mm ahead of the RGB lens, distinct viewpoints, same spp | Independent per-eye camera noise | Matching, disparity, calibration error | Mitsuba | Equal render | 16.9 vs 20.2 ms for the pair; fast renders carry an unused normals AOV (I-13) | measurements.grab_jobs, emulated.stereo_offsets | Implemented; known-depth tests pending |
| Polarization | `fresnel_diffuse_from_normals` on fast RGB normals, n = 1.5, S3 = 0 | `mitsuba_stokes`: spectral polarized path tracing, S0–S3 | None; fast reads `fast_rgb`, physical has its own render | Real polarized transport, material-dependent, specular reflection | Analyzer extinction, mosaic, sensor noise (opt-in analyzer only) | Mitsuba (stokes integrator) | Physical needs a whole extra render; fast is nearly free | 24.9 ms vs 0 ms extra | scene_dict.build_scene_dict, polarization.py | Implemented; optical acceptance at 128/32 passed 256/256 reset views |
| iToF | `idealized_depth`: phase 2fd/c mod 1 | `visionsim_simulate_measurements_noisy`: VisionSIM direct-light taps on lens distance and albedo × cos θ, tap noise, LSQ decode | Both read the distance AOV of an RGB-family render; neither adds a render | 1/d² falloff, ambient, shot and read noise, saturation | Multipath (opt-in approximation only), NIR reflectance, active illumination transport | Mitsuba depth + VisionSIM | VisionSIM encode only | Encode not separated in the smoke log; P2.2 | emulated.itof_taps, measurements.py | Depth agrees with Cycles (0.001 mm median); noise values assumed |
| Events | `ideal_log_contrast`: per-pixel log contrast against last-event level | `visionsim_generate_events`: v2e on denoised luminance × 255, one frame per snapshot | Separate fixed-seed, denoised intensity renders at the same spp | Threshold mismatch, shot noise 1 Hz, leak, photoreceptor filter | Sub-frame motion (opt-in), voxel grids, latency | Mitsuba + VisionSIM v2e | Equal render; v2e encode extra | 9.0 vs 10.6 ms render | stream._live_events, emulated.event_records | Implemented; temporal sampling insufficient for fast motion (docs/sensors.md issue 4) |
| IMU | `ideal_kinematics_quantized`: last three poses, rounded to 0.05 | `visionsim_emulate_imu` over 25 poses at 500 Hz, noise and random-walk bias | Same pose history; no render | White noise, bias random walk | Scale, misalignment, saturation, timestamp jitter | VisionSIM | Negligible | Not separated | stream._live_imu, methods.ideal_imu | Gravity convention confirmed (9.80 m/s² at rest); noise is VisionSIM default, 3–4× the cited paper |

**Why fast and physical RGB, stereo and events cost about the same.** Since 2026-12-13 both stacks render the same scene at the same spp and seed; only post-processing differs. Fast polarization is the only large saving. When both stacks are collected, the fast RGB, stereo and event renders likely duplicate physical renders that differ only in AOVs. This is expected, not verified (I-13). Two structural costs apply to every render: the spectral-polarized variant (about 1.7× the RGB variant on a Cornell box; kitchen1 unmeasured, I-12) and unbounded path depth for RGB-family renders (I-11).

**Branch-only options, now on main and off by default:** event_subframes (re-renders interpolated poses), indirect_itof (one diffuse bounce between visible patches, no occlusion), rectify_stereo (offsets eyes along the camera axis), save_stokes (EXR write), analyzer_gain (linear analyzer with photon noise). All are experimental in the registry and none has validation evidence.

## P1.4–P1.5 — Rendering and sensor registries

`configs/registry/rendering_parameters.yaml` (67 entries) and `sensor_parameters.yaml` (89 entries) hold every Stage 1 and Stage 2 item. Each entry has id, name, category, kind (continuous, integer, ordinal, categorical, binary), units, status, affected sensors and stacks, change class (scene semantics, measurement or execution), description, and where implemented: source file and symbol, default, range, candidates, runtime mutability, rebuild and reinitialization needs, dependencies, incompatibilities, expected cost, physical effect, relevance, validation method, references, evidence and verification date. File headers record the implementation commit and review date.

`src/sensor_sim/registry.py` validates schema, unique ids, references, backends, kind against default type, ranges and candidates, that each source file and symbol exists, that verified entries carry evidence and a date, and that each `config_path` or `constant` default equals the running code. `tests/test_registry.py` runs it and checks that each rule rejects a broken copy. Tables: `uv run python scripts/experiments/registry_tables.py OUT_DIR` (written to parameter-inventory/).

| File | Verified | Implemented, unverified | Backend-supported | Experimental | Proposed | Unsupported | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| rendering_parameters.yaml | 3 | 41 | 10 | 3 | 6 | 4 | 67 |
| sensor_parameters.yaml | 1 | 67 | 0 | 6 | 14 | 1 | 89 |

Verified: render.spp, render.film_px, camera.near_clip and time.stack (fast or physical). Almost everything else is "implemented but unverified": the code uses the value, but no measurement checks its effect. Most sensor constants are assumed values, not calibrations.

Answers to the Stage 1 acceptance questions: (1) the registry lists what exists; (2) 17 values are configurable without code changes (entries with config_path), the rest are module constants or library defaults; (3) backend support is in backend_capabilities.yaml; (4) each entry's `physical` field; (5) P1.7; (6) each pending factor's blocker in search_space.yaml.

## P1.6 — Backend capability matrix

`configs/registry/backend_capabilities.yaml` separates what each backend offers from what the repository integrates, for Mitsuba 3, Isaac RTX, Blender Cycles, Blender EEVEE and VisionSIM.

| Backend | Installed | Integration | How capabilities were established |
|---|---|---|---|
| Mitsuba 3 | 3.9.1, Dr.Jit 1.5.0, five variants | Every sensor film | Plugin load probe and Cornell-box timing (parameter-inventory/mitsuba-capabilities.json): path, direct, volpath, prb, ptracer, aov, stokes (nested), five samplers, five filters, thinlens, pplastic, polarizer, retarder and OptixDenoiser load |
| Isaac RTX | Isaac Sim 5.1.0.0 | None; renderer off | Omniverse RTX documentation (links in the file). Not tested; 5.1 defaults unconfirmed |
| Blender Cycles | 4.5.9 LTS | Depth check script only | Engine and OptiX/CUDA device probe |
| Blender EEVEE Next | 4.5.9 LTS | None | Engine probe |
| VisionSIM | 0.2.0 + 2 patches | iToF, events, IMU | Source inspection; emulate.rgb, interpolate and the Blender rendering service are unused |

Cornell box, 128 px, 32 spp, RTX 5080, median of 3 after warm-up (toy scene, not representative of kitchen1): path in cuda_ad_rgb 1.3 ms (depth 2), 1.6 ms (depth 8 and unbounded); cuda_ad_spectral_polarized 2.2, 2.6 and 2.8 ms; stokes at depth 8 4.3 ms.

Unresolved: Isaac RTX controls are documented but not exercised, and no Isaac camera exists in the repository (P2.4). No backend other than Mitsuba offers polarized transport.

## P1.7 — Initial search space

`configs/registry/search_space.yaml`. Only verified entries may appear under `verified`; the validator enforces it.

| Factor | Values | Status |
|---|---|---|
| Film size | 128, 256, 512 px | Verified |
| Samples per pixel | 1, 4, 16, 32, 64, 256 | Verified |
| Sensor stack | physical, fast | Verified |
| Maximum path depth | 1, 2, 4, 8, 16 | Pending: fixed in code, different for RGB and Stokes |
| RGB denoising | off, on | Pending: no switch |
| Backend | Mitsuba, Isaac RTX | Pending: no Isaac camera |
| Noise | disabled, calibrated, assumed | Pending: constants are assumed; no calibration exists |
| Observation frequency | 5, 10, 20 Hz | Pending: tied to the 20 Hz control step |
| Communication | file, memory (save_stokes) | Pending: effect unmeasured |

Verified subset: 3 × 6 × 2 = 36 configurations. With every pending factor: 12,960 before constraints. Up to 1024 spp for convergence stays outside the search and belongs to P5.1. Development default 128 / 32 / physical; historical reference 256 / 64 / physical.

## Issue register

| ID | Issue | Evidence | Impact | Next action |
|---|---|---|---|---|
| I-01 | Frozen and timing checkpoint links omit runs/ (missing_scene_provenance) | Y/frozen/logs/*-1.log | 16 P2.1 jobs cannot start | P2.1 |
| I-02 | Worktrees share main's .venv; without PYTHONPATH=<worktree>/src they run main's code, and a syncing `uv run` re-points main's editable install | `readlink -f .venv` | Wrong-source runs | Set PYTHONPATH and UV_NO_SYNC=1 in any new worktree |
| I-03 | Y/env sources X/env, which puts the removed kitchen17 worktree's src on PYTHONPATH and `cd`s into it | control17/env | X and Y env scripts no longer work as written | P2.1: write a new env pointing at a cfbd179 worktree |
| I-04 | checkpoint_key omits film_px and spp | config.py | Two render settings in one run folder share checkpoints | Mitigated by pins; decide in P4.4 |
| I-05 | k17-wrist.service failed (IndexError, wrist_replay.py line 115) | control17/wrist.log | Wrist replay diagnosis incomplete | Check the committed script before using its results |
| I-06 | Divergent uncommitted profiling work in main and /tmp/sensor_sim-team-report | `git diff` in both | /tmp may be cleared on reboot | Researcher to choose; copy the /tmp diff somewhere durable |
| I-07 | place-t-profile.yaml: committed 512 px, uncommitted 256 px (plus matching uncommitted test pin) | working tree | Committing the edit changes a published config's renders | Researcher to commit or drop |
| I-08 | Expert success 114/128, below 116/128 | registered.json gate | Policy findings exploratory | P2.5 |
| I-09 | SENSOR_SIM_RESULTS_DIR unset | .env | Evidence written to hologram by hand | Set it, or confirm the path |
| I-10 | New worktrees lack tools/, so Blender resolves only with SENSOR_SIM_BLENDER | env_manifest run | Blender scripts fail in worktrees | Set SENSOR_SIM_BLENDER in .env |
| I-11 | RGB-family renders use unbounded path depth; the Stokes render uses 8 | backend.rgb_integrator, scene_dict.build_scene_dict | Physical RGB and polarization differ in transport; depth is not a controllable factor | Expose one depth parameter (P4.1) |
| I-12 | Every render, including plain RGB, runs in cuda_ad_spectral_polarized | variant.VARIANT | About 1.7× cost on a toy scene | Measure on kitchen1 (P2.3) |
| I-13 | Fast RGB, stereo and event renders likely duplicate physical renders (same scene, spp, seed); fast stereo also renders an unused normals AOV | grab_jobs, wrist.MitsubaWrist | Paired collection may render nearly twice what it needs | Verify film equality, then share renders (P2.2) |
| I-14 | STEREO_FOCAL_PX = 320 matches only a 512 px film; its one user, disparity_from_depth, has no callers | sensors/base.py, methods.py | Wrong disparity if anyone uses it at 128 px | Derive from fov and film or remove |
| I-15 | The 20 MHz iToF frequency is hard-coded in three places | methods.ITOF_HZ, emulated.itof_taps, measurements.ITOF_RANGE_M | Changing one desynchronizes them | Use one constant before making frequency a factor |
| I-16 | v2e and IMU parameters are library defaults not passed by the code | stream._live_events, _live_imu | A VisionSIM update could change them; the event emulator file is digested but the IMU module is not | Pass them explicitly from the registry (P4.1) |
| I-17 | Main no longer reproduces the reference observation digest after the wrist17 merge | reference-digests.jsonl | Frozen evaluation of reference checkpoints must run from cfbd179 | P2.1 from a detached cfbd179 worktree |

## Decisions

- **D-1 (made by the agent)** Pin render settings in every config. Reason: the default moved to 128 px and checkpoint keys ignore render settings.
- **D-2 (made by the researcher, 15:00 HST)** Merge all branches into main and remove them; use 128 px / 32 spp as the development default. Consequence I-17.
- **D-3 (made by the agent)** Keep the researcher's uncommitted 256 px pin for place-t-profile.yaml in the working tree, uncommitted (I-07).
- **D-4 (made by the agent)** Admit only verified parameters to the search space. Path depth, denoising, backend, noise, observation rate and communication are pending, each with its blocker.

## Next action

Phase 2. P2.1 first, from a detached worktree at cfbd179 with its own env file (I-03, I-17). Measuring kitchen1 cost for I-11, I-12 and I-13 belongs to P2.2 and P2.3.

## Independent review against Stages 0–2 and P1.1–P1.7

December 17, 2026. The original report matched both published copies before this addendum. Both published SHA-256 manifests passed. Keep those snapshots immutable. The current checkout is on main 041a932, synchronized with origin/main at review. The earlier worktree list in the implementation plan is historical.

| Task | Audit result | Remaining limitation |
|---|---|---|
| P1.1 | Merged baseline, explicit 128/32 default, old pins and reference hashes recorded. | Reproduce earlier weights under cfbd179. A valid path alone cannot fix a changed digest. |
| P1.2 | Closed-loop diagram and smoke trace cover shared renders, state, encoding and actions. | Core trace is much more detailed than the secondary workflows. See supplement below. |
| P1.3 | Six paired implementations traced. The original timing row is a one-spp smoke snapshot. | Use repeated P2.3 timings before drawing conclusions about relative cost. |
| P1.4–5 | 67 rendering and 89 sensor entries. All have type, description and modalities. | Original exports left cost blank on 147 rows and task relevance blank on 150. Ranges were absent on 123, defaults absent on 37. Some controls are unsupported or fixed. |
| P1.6 | Five backend families documented with different levels of support. | A backend feature is not proof of repository integration. Native RTX requires an explicit camera. |
| P1.7 | Only film size, spp and stack are admitted to search. Near clip also has evidence. | Six factors remain pending. Do not assume the 36 combinations have individually passed. |

[Revised meeting inventory](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/baseline/phase2/inventory/meeting-inventory.csv) links capabilities by parameter ID. Each backend cell gives backend status followed by repository status. Unmapped means no explicit link. Expected cost drivers and task hypotheses are qualitative. Unspecified ranges require further verification. The exporter leaves the machine registry and verified search subset unchanged. Use the original YAML and cited implementation for provenance. This is a documented inventory with gaps, not complete physical validation.

### Secondary workflow supplement

- Collection uses the expert at each action step. In the reference campaign control_bank.Replay verifies the compressed packet trace SHA-256 before replay. Rerendered observations use the same states and actions. Use the full episode as the split unit.
- Training reads stored observations and actions, normalizes using training data, batches to the ACT device and saves weights and metrics. Compare final/metrics.json and the actual weight hash before inference. Offline sampling reuses observations without calling the renderer.
- Evaluation loads the source checkpoint and validates its original configuration before applying the target view. Compare raw initial pose records as well as start IDs. Record each replan separately from each 50 ms action.
- Replay via verify_run.SensorReplay reconstructs transforms from recorded state. Re-rendered visualizations may differ from original measurements. Use the SHA-checked packet bank for controlled cost studies.
- Profiling via eval.profile.run_isolated measures a serial pair. The live stream can overlap work. Use exclusive spans for attribution and the capture-to-action wall clock for deadline checks. Never add nested inclusive spans or shared render reads twice.

The parameter inventory and search shortlist meet the initial documentation milestone with these limitations. Keep unverified effects out of optimization. See [Phase 2](phase-2-baseline-and-validation.md) for validation progress.
