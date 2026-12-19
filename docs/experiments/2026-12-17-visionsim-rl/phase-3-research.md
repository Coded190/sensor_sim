# Phase 3 — Research, optimization, policies and benchmarks

[Meeting answers](meeting-answers.md) · [Plan](implementation-plan.md#phase-3--research-optimization-policies-and-benchmarks) · [Progress](progress.md) · [Phase 4 infrastructure](phase-4-experimental-infrastructure.md)

**Created** December 17, 2026 HST · **Branch** main at 041a932 with uncommitted Phase 3–4 files · **Status** P3.1–P3.5 and P3.7 complete as of 19:45 HST, including the proceedings sweep, full reads of the closest papers and the power analysis behind the margin choice. P3.6 is skipped by the researcher's instruction (December 17) and stays blocked at access. No training, model downloads or paid API calls.

Sources were checked on December 17, 2026. Licenses and last push dates come from the GitHub REST API (`/repos/<owner>/<name>` and `/license`). Model sizes, latency and memory figures are published claims unless marked measured. Recheck before a camera-ready citation. Every recommendation is a proposal until a pilot tests it.

## P3.1 — Related work and research gap

### Matrix

| Work | Year and venue | Question | Method and setting | Evidence | Limits for us | Code |
|---|---|---|---|---|---|---|
| Domain randomization, Tobin et al. [arXiv 1703.06907](https://arxiv.org/abs/1703.06907) | IROS 2017 | Can random non-realistic rendering transfer? | Randomize textures, lights and cameras for object localization | Real localization from simulated images only | Varies appearance and ignores cost. No sensor physics. | — |
| SimOpt, Chebotar et al. [arXiv 1810.05687](https://arxiv.org/abs/1810.05687) | ICRA 2019 | Fit simulator parameter distributions to real rollouts | Iterative distribution update from real trajectories | Two real robot tasks | Optimizes realism, not cost | — |
| BayesSim, Ramos et al. [arXiv 1906.01728](https://arxiv.org/abs/1906.01728) | RSS 2019 | Posterior over simulator parameters | Likelihood-free inference | Control tasks | Physics parameters only | — |
| Learning to Simulate, Ruiz et al. [arXiv 1810.02513](https://arxiv.org/abs/1810.02513) | ICLR 2019 | Choose simulator parameters to maximize downstream accuracy | Policy-gradient search over a synthetic data generator | Vision tasks with a downstream model in the loop | **Closest formulation.** Maximizes accuracy with no compute constraint or sensor physics. | — |
| Meta-Sim, Kar et al. [arXiv 1904.11621](https://arxiv.org/abs/1904.11621) | ICCV 2019 | Learn scene-graph attributes to match a target distribution | Distribution matching and downstream reward | Detection | Scene content, not render or sensor fidelity | — |
| Automatic domain randomization, OpenAI [arXiv 1910.07113](https://arxiv.org/abs/1910.07113) | arXiv 2019 | Grow randomization ranges automatically | Curriculum over physics and vision parameters | Real in-hand manipulation | Very large compute. Robustness, not minimum cost. | — |
| Sim2Real predictivity, Kadian et al. [arXiv 1912.06321](https://arxiv.org/abs/1912.06321) | RA-L 2020 | Does simulated performance predict real ranking? | Tune simulator to maximize sim–real correlation | Navigation | Establishes predictivity as a metric. Not cost-aware. | Habitat |
| PolaRiS, Jain et al. [arXiv 2512.16881](https://arxiv.org/abs/2512.16881) (UW, Stanford, Berkeley, Physical Intelligence and others) | RSS 2026 ([p062](https://www.roboticsproceedings.org/rss22/p062.pdf)); arXiv v2 Dec 30, 2025 | Can real-to-sim scenes rank generalist policies as the real world does? | 2D Gaussian splatting from a 2–5 min phone video, mesh in Isaac Sim for contact; π0, π0-FAST, PaliGemma-binning and π0.5 on DROID; 6 paired environments, 20 real and 50 simulated rollouts per policy and task | Mean Pearson r = 0.9, worst environment r = 0.81. The rendering ablation (splat, ray traced, untextured) is qualitative: "all simulation variants can provide decently correlated results", splats correlate best | Evaluation fidelity, not training. **No render cost reported for the variants.** Scene build < 30 min on an RTX 4090 | Tools stated as open source; license not stated |
| RobotArena∞ 360, Lo et al. [arXiv 2612.15479](https://arxiv.org/abs/2612.15479) (CMU) | arXiv v1 Dec 9, 2026 | Can one real image plus a task build a simulated twin with a state-based scorer? Which mismatches change scores? | 3D Gaussian background, segmented objects, Genesis-based Eden with the Nyx ray tracer; 20 DROID environments, six DROID policies incl. π0.5 and GR00T N1.7 | Shadow receiver, controller gains and sync/async each varied one at a time. Shadows change policies "in different directions" (no numbers in the readable text). Evaluator agrees with human preference 0.768 vs 0.684 for GVL | One-factor sensitivity, 3 episodes per task. **No render cost and no search over settings** | Not linked from the paper |
| Sim-to-real VLA study [arXiv 2603.22876](https://arxiv.org/abs/2603.22876) (CUHK-Shenzhen) | arXiv v2 Jun 29, 2026 | Which factors drive zero-shot sim-to-real of VLAs? | OpenVLA-OFT on five RoboTwin 2.0 bimanual tasks, real Piper arm. **Three render presets**: ray traced 32 spp, depth 8, denoised; ray traced 4 spp, depth 4, no denoiser; raster 4 spp | Real success rises with fidelity, e.g. Place Empty Cup 22/40, 12/40, 8/40 and Click Bell 15/20, 14/20, 3/20. Gains are "marginal beyond the medium setting" | **Closest empirical evidence.** Fixed presets, no cost measurement, no per-factor separation (spp, depth and denoiser change together) | Not stated |
| GS-Playground [arXiv 2604.25459](https://arxiv.org/abs/2604.25459) (THU and 12 partners) | RSS 2026 (p093, per arXiv comment); v2 Aug 4, 2026 | Photorealistic rendering at RL throughput | Batched 3D Gaussian splatting with parallel physics. Pruning to 30% of static Gaussians | 10⁴ FPS over 2048 environments at 640×480 on an RTX 4090. Pruning lowers PSNR 27.15 → 26.87 with "negligible" imitation-policy effect (no numbers). Sim-to-real grasp 18/20 | Reports cost **and** fidelity but at one fixed operating point | Project page, license not stated |
| EVIS [arXiv 2607.08098](https://arxiv.org/abs/2607.08098) (Johns Hopkins) | arXiv v3 Dec 7, 2026 | Closed-loop event-camera simulation in Isaac Sim | Keyframe rate × upsampling (1000×1 to 30×8), six sensor non-idealities; Franka ball catching | Speed MAE 2.75 rad/s at 1000×1, 5.75 at 250×4, 7.10 at 125×8. Generation time 5:32, 2:35, 1:50 for those settings. 254/256 simulated catches | **Measures a per-modality fidelity–cost trade-off** but compares fixed settings; no task-level constraint or optimizer | [GitHub](https://github.com/spikelab-jhu/isaac-sim-event-camera-plugin), license not stated |
| v2e, Hu et al. [arXiv 2006.07722](https://arxiv.org/abs/2006.07722) | CVPRW 2021 | Realistic event synthesis from frames | Threshold variation, leak, shot noise | Used by our physical event path | Needs dense frames for temporal fidelity | [MIT](https://github.com/SensorsINI/v2e) |

Optimization references: random search, Bergstra and Bengio, JMLR 13 (2012). Hyperband, Li et al. [arXiv 1603.06560](https://arxiv.org/abs/1603.06560), JMLR 2018. NSGA-II, Deb et al., IEEE TEC 6(2), 2002. qNEHVI, Daulton et al. [arXiv 2105.08195](https://arxiv.org/abs/2105.08195), NeurIPS 2021. Multi-fidelity BO, Kandasamy et al. [arXiv 1703.06240](https://arxiv.org/abs/1703.06240), ICML 2017. LinUCB, Li et al. [arXiv 1003.0146](https://arxiv.org/abs/1003.0146), WWW 2010. Active domain randomization, Mehta et al. [arXiv 1904.04762](https://arxiv.org/abs/1904.04762), CoRL 2019. Implementations: [BoTorch](https://github.com/meta-pytorch/botorch) (MIT), [Ax](https://github.com/meta/Ax) (MIT), [Optuna](https://github.com/optuna/optuna) (MIT, includes NSGA-II and TPE).

### Proceedings sweep (December 17, 2026)

Method: dated web searches (extended mode) for RSS 2025, RSS 2026 and CoRL 2025 papers on rendering fidelity, sensor simulation, multi-fidelity simulation and cost-aware simulator optimization, plus one search each for policy success against spp or denoising and for Bayesian optimization of rendering parameters. The closest five hits were read in full or, where a PDF failed to parse, from the arXiv HTML. This is a targeted sweep, not a crawl of every accepted paper; a manual pass through the RSS 2026 and CoRL 2025 title lists remains a cheap check before submission.

| Found | Venue check | Relevance |
|---|---|---|
| PolaRiS (above) | RSS 2026 p062 confirmed by the proceedings PDF header | Evaluation fidelity; qualitative rendering ablation |
| GS-Playground (above) | RSS 2026 per the arXiv comment; proceedings PDF did not parse | Throughput and fidelity at one operating point |
| X-Sim, [CoRL 2025](https://mlanthology.org/corl/2025/dan2025corl-xsim/) | Confirmed | Real-to-sim-to-real from RGB-D video; no fidelity ablation |
| Sim-to-real VLA study, RobotArena∞ 360, EVIS (above) | arXiv only | Closest fidelity evidence; no cost optimization |
| Real-Sim-Real loop [arXiv 2503.10118](https://arxiv.org/abs/2503.10118) | arXiv | Drops a visual loss from simulator tuning because high-fidelity rendering is too costly (from the abstract and search snippet; not read in full) |
| BayRn, Muratore et al. | Earlier work | Bayesian optimization over domain-randomization parameters for real return; physics, not rendering cost |

No search returned a paper that measures policy success against spp, path depth or a denoiser one factor at a time, or that optimizes render or sensor settings against compute under a success constraint.

### Gap VisionSim-RL can address

1. Prior simulator search maximizes realism, robustness or downstream accuracy. None of the sources above minimizes **render and sensor compute** subject to a **policy-success constraint**. The nearest empirical work (arXiv 2603.22876) moves spp, depth and denoising together across three presets and reports no cost; EVIS and GS-Playground report cost at fixed settings.
2. They vary scene content or physics. They do not ablate **light transport, sampling and per-modality sensor physics** (polarization, iToF multipath, event thresholds) under one cost accounting.
3. Our P2.1 result shows a frozen policy is sensitive to film and sampling changes. We have not yet separated observation-distribution sensitivity from the benefit of training fidelity (Experiments A and B in the original Stage 13). That separation is a testable contribution.

4. Our replay pilot already separates the factors that 2603.22876 confounds: on Kitchen1, 16 spp and path depth 2 each change the RGB policy tensor by about 0.035 MAE, while depth 8 is within 2e-5 of unbounded and Stokes depth 8 equals unbounded to 2e-15 ([Phase 4](phase-4-experimental-infrastructure.md)).

## P3.2 — Problem formulation

- **x** registered configuration: the verified factors `render.film_px`, `render.spp` and `time.stack`. Add pending factors only after P4.2 verifies them.
- **c** context: scene, task, sensor set, policy and hardware. Kitchen1 Push-T, ACT and RTX 5080 initially.
- **P(x,c)** paired task success over fixed starts and training seeds 0–2. **C(x,c)** GPU-seconds per complete observation and per training campaign from the [cost calculator](../../../scripts/experiments/training_cost.py). **L95(x,c)** warm capture-to-action p95. **F_m(x,c)** per-modality error against a P5.1 reference.

> minimize C(x,c) subject to LCB₉₅[P(x,c) − P_ref(c)] ≥ −ε, L95(x,c) ≤ budget, and F_m(x,c) within tolerance for each modality m.

Report the nondominated set alongside the constrained optimum. Report a comparison whose interval spans −ε as inconclusive.

**Margin ε.** The power analysis ([fidelity_stats.py](../../../scripts/experiments/fidelity_stats.py), output [power.json](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/phase4/power.json)) uses the measured spread of start-quartet differences in P2.1: σ = 7.0 pp for RGB (6.0% vs 0.1% success, 5.9% of paired episodes disagree) and 8.6 pp for RGB+polarization (12.4% vs 4.4%, 12.1% disagree). Rule: 95% lower bound clears −ε, true difference 0, 80% power. Counts are start quartets per seed × view cell; the current design has 32 (128 starts).

| Scenario (basis) | σ pp | ε = 5 pp | ε = 2.5 pp | Power of the current 32 quartets at 5 / 2.5 pp |
|---|---:|---:|---:|---:|
| RGB, P2.1 (measured) | 7.0 | 16 (simulated 20) | 62 (simulated 66) | 0.98 / 0.52 normal; 0.94 / 0.53 simulated |
| RGB+pol, P2.1 (measured) | 8.6 | 23 (simulated 25) | 92 (simulated 97) | 0.91 / 0.38 normal; 0.94 / 0.44 simulated |
| 25% of pairs disagree (assumed) | 13.4 | 57 | 227 | 0.56 / 0.18 |
| 40% of pairs disagree (assumed) | 17.0 | 91 | 363 | 0.38 / 0.13 |

"Simulated" resamples the observed quartets and runs the bootstrap test itself; it needs 5–25% more quartets than the normal formula. Assumed rows use the pooled design effect 1.73 measured in P2.1. A Holm family of four comparisons raises the measured 5 pp counts to 22 and 33 quartets. **Conclusion:** at today's low success rates, 128 starts per cell supports ε = 5 pp; ε = 2.5 pp needs 264–388 starts. A competent policy near 50% success disagrees more often, so even ε = 5 pp would need 228–364 starts per cell. **Team decision needed:** pick ε, then recompute counts from the first matched-baseline outcomes before confirmation.

## P3.3 — Optimization methods

| Method | Mixed and conditional parameters | Noisy success | Multi-objective | Parallel | Context transfer | Overhead | Use here |
|---|---|---|---|---|---|---|---|
| One-at-a-time ablations | Yes | Paired tests | Report each | Yes | No | None | **First.** Required by P5.2. |
| Grid search | Yes, small spaces | Replicates | Post hoc Pareto | Yes | No | None | Verified subset has 36 cells |
| Random and Sobol | Yes | Replicates | Post hoc | Yes | No | None | **Equal-budget baseline** for every selector |
| Successive halving and Hyperband | Yes | Weak at low trial counts | No, without extensions | Yes | No | Low | Useful when cheap sensor-replay metrics predict success |
| Constrained or multi-objective BO (qNEHVI) | Conditional with care | Yes, noisy EHVI | Yes | Batch | Through context features | GP fitting, seconds | **Recommended advanced method** once five or more factors pass P4.2 |
| NSGA-II | Yes | Needs replicates | Yes | Population | No | Many evaluations | Only if evaluations become cheap (replay metrics) |
| Learned surrogate | Yes | Calibrate | Yes | — | Yes, with features | Training data | Phase C, from logged trials |
| Contextual bandit | Discrete arms | Yes | Scalarized | Yes | **Yes** | Low | One choice per scene or task. Static selection. |
| Reinforcement learning | Yes | Yes | Scalarized | — | Yes | High | Only if fidelity changes within an episode. Show value beyond a bandit first. |

**Recommendation.** Use paired single-factor ablations and random search as baselines. Then use constrained noisy BO in BoTorch or Ax with a multi-fidelity proxy: sensor-replay error and cost are cheap, while policy success is expensive. Train a surrogate across contexts and add a contextual bandit once two or more contexts exist. A learned configuration policy is warranted only if it beats these baselines at equal GPU-hours. Keep the selector separate from ACT.

## P3.4 — Robot policies

Published figures unless marked measured. All repositories are public. A blank latency means the source did not give a comparable figure.

**Measured here** (`sensor-sim profile`, RTX 5080, CUDA-synchronized forward medians, untrained weights; [profile summary](/mnt/hologram/projects/sensor-sim/results/place-t-profile/20261211-115238-cef9636/report/profile/profile_summary.md), December 11): ACT 3.1 ms (p95 4.9), in-repo Diffusion 3.9 ms with 8 denoising steps (p95 4.6), SmolVLA 87 ms (p95 90; 85 ms network, 0.5 ms IPC). Against the 50 ms forward budget ACT and Diffusion use 6–8%; SmolVLA uses 1.73×, but its chunk of 8 actions still fits the 400 ms chunk period. The in-repo Diffusion is a small model, not the paper's U-Net.

| Policy | Paper | Architecture | Parameters | Inputs and history | Actions | Weights and training code | License (code) | Memory and latency (published) | Extra sensors | Integration |
|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** | Zhao et al. [2304.13705](https://arxiv.org/abs/2304.13705), RSS 2023 | CVAE transformer, ResNet18 | ~80M (paper) | Images + joints, 1 step | Chunks | Code yes. Weights task-specific. | [MIT](https://github.com/tonyzhaozh/act) | **Measured 3.1 ms forward** | **Our sensor encoders already integrated** | Done |
| Diffusion Policy | Chi et al. [2303.04137](https://arxiv.org/abs/2303.04137), RSS 2023 | CNN or transformer denoiser | Depends on variant | Images + state, 2 steps | Chunks, iterative denoising | Code yes. Task checkpoints. | [MIT](https://github.com/real-stanford/diffusion_policy) | Denoising steps dominate latency | Per-camera encoders | Low (LeRobot) |
| Consistency Policy | Prasad et al. [2405.07503](https://arxiv.org/abs/2405.07503), RSS 2024 | Distilled diffusion | As DP | As DP | One or few steps | Code yes | [MIT](https://github.com/Aaditya-Prasad/consistency-policy) | Faster sampling than DP (paper) | As DP | Medium |
| SmolVLA | Shukor et al. [2506.01844](https://arxiv.org/abs/2506.01844), 2025 | SmolVLM + ~100M flow action expert | 450M | RGB, language, state | Chunks, async inference | `lerobot/smolvla_base` | [Apache-2.0](https://github.com/huggingface/lerobot) | Consumer GPU or CPU (paper) | RGB-pretrained. Other sensors need image encoding or adapters. | Low via LeRobot |
| VLA-Adapter | [2509.09372](https://arxiv.org/abs/2509.09372), AAAI 2026 | Qwen2.5-0.5B + bridge policy | ~0.5B backbone | RGB, language, proprio | Chunks | Weights and code | [MIT](https://github.com/OpenHelix-Team/VLA-Adapter) | Trains in hours on one consumer GPU (paper) | RGB-oriented | Medium. **Efficient SmolVLA alternative.** |
| Octo | [2405.12213](https://arxiv.org/abs/2405.12213), RSS 2024 | Transformer + diffusion head | 27M (Small), 93M (Base) | RGB, language or goal image | Chunks | Weights and code | [MIT](https://github.com/octo-models/octo) | Small | Designed for new observation tokenizers | Medium (JAX). Repository inactive since Jul 2024. |
| TinyVLA | [2409.12514](https://arxiv.org/abs/2409.12514), RA-L 2025 | Small VLM + diffusion head | Several sizes | RGB, language | Chunks | Code | [MIT](https://github.com/liyaxuanliyaxuan/TinyVLA) | Faster than OpenVLA (paper) | RGB | Medium |
| OpenVLA / OFT | [2406.09246](https://arxiv.org/abs/2406.09246), CoRL 2024; [2502.19645](https://arxiv.org/abs/2502.19645) | Llama-2 VLA | 7B | RGB, language | Tokens; OFT parallel chunks | Weights and code | [MIT](https://github.com/openvla/openvla) | Large GPU. OFT improves speed. | RGB | High cost |
| π0 / π0.5 (openpi) | [2410.24164](https://arxiv.org/abs/2410.24164); [2504.16054](https://arxiv.org/abs/2504.16054) | PaliGemma + flow expert | ~3B | RGB, language, state | Chunks | Weights and code | [Apache-2.0](https://github.com/Physical-Intelligence/openpi) | README: inference >8 GB, LoRA >22.5 GB, full >70 GB | RGB | Medium. Fits our 16 GB GPU for inference only. |
| GR00T N1.6 | NVIDIA, Dec 2025 ([card](https://huggingface.co/nvidia/GR00T-N1.6-3B)) | VLM + flow transformer | 3B | RGB, language, state | Chunks | Weights and code | Code [Apache-2.0](https://github.com/NVIDIA/Isaac-GR00T); **weights non-commercial** per NVIDIA | Not checked | RGB | Medium, humanoid focus. N1.7 is reported as commercially licensed. |
| DreamZero (world action model) | [2602.15922](https://arxiv.org/abs/2602.15922), ICLR 2026 | Video diffusion backbone predicting video + actions | 14B | RGB, language | Chunks at ~7 Hz after a reported 38× speedup | DROID and AgiBot checkpoints | [Apache-2.0](https://github.com/dreamzero0/dreamzero) | Beyond one RTX 5080 (inferred from 14B) | RGB video | High. Survey only. |

**Recommendation.** (1) Lightweight baseline for large sweeps: **ACT**, already integrated and paired. (2) Representative modern policy: **Diffusion Policy**, with Consistency Policy as its faster variant, which tests whether the fidelity conclusions depend on the action decoder. (3) Pretrained exploratory model: **SmolVLA**, with VLA-Adapter as the efficient alternative. π0.5 fits inference only on this GPU. Defer world action models. Per George, no new policy training now.

## P3.5 — Benchmarks, datasets and tasks

Code licenses come from the GitHub API. Asset licenses can differ.

| Benchmark | Simulator | Tasks and scenes | Demonstrations | Sensors | Materials and lighting | Isaac compatibility | License | Integration |
|---|---|---|---|---|---|---|---|---|
| Push-T ([gym-pusht](https://github.com/huggingface/gym-pusht)) | 2D | 1 | Human | Rendered 2D | None | Our Kitchen1 port exists | Apache-2.0 | Done |
| robomimic [2108.03298](https://arxiv.org/abs/2108.03298) | MuJoCo (robosuite) | 5 core tasks | Human, graded quality | RGB, depth | Limited | No | [MIT](https://github.com/ARISE-Initiative/robomimic) | Medium |
| MimicGen [2310.17596](https://arxiv.org/abs/2310.17596) | robosuite | Generated variants | Generated from a few human demos | RGB | Limited | No; method also in Isaac Lab Mimic | NVIDIA License (restrictive) | Medium |
| LIBERO [2306.03310](https://arxiv.org/abs/2306.03310) | robosuite | 130 tasks | 50 human demos per task | RGB | Limited | No | [MIT](https://github.com/Lifelong-Robot-Learning/LIBERO) | Medium |
| ManiSkill3 [2410.00425](https://arxiv.org/abs/2410.00425) | SAPIEN | Many tasks, GPU parallel | Motion planning and RL | RGB, depth, segmentation; ray tracing option | Configurable | No | [Apache-2.0](https://github.com/mani-skill/ManiSkill) | Medium |
| RLBench [1909.12271](https://arxiv.org/abs/1909.12271) | CoppeliaSim | 100 tasks | Unlimited scripted | RGB, depth, masks | Limited | No | **Imperial College temporary license** | High (license and engine) |
| Meta-World [1910.10897](https://arxiv.org/abs/1910.10897) | MuJoCo | 50 | Scripted policies | RGB | Minimal | No | [MIT](https://github.com/Farama-Foundation/Metaworld) | Low, but low visual realism |
| CALVIN [2112.03227](https://arxiv.org/abs/2112.03227) | PyBullet | 34 tasks, 4 environments | Teleoperated play | RGB, depth, tactile | Limited | No | [MIT](https://github.com/mees/calvin) | Medium |
| RoboCasa365 [2603.04356](https://arxiv.org/abs/2603.04356) | MuJoCo (robosuite) | 365 tasks, 2,500 kitchens | 600+ h human plus synthetic | RGB, depth | **Many textures and appliances** | Not native | Code MIT, assets CC BY 4.0 | High. Strong kitchen diversity. |
| BEHAVIOR-1K [2403.09227](https://arxiv.org/abs/2403.09227) | OmniGibson **on Isaac Sim** | 1,000 activities | Partial | RGB, depth, segmentation | Rich | **Yes** | [MIT](https://github.com/StanfordVL/BEHAVIOR-1K) | High. Mobile manipulation, heavy assets. |
| Isaac Lab manipulation and Mimic | Isaac Sim | Franka lift, stack, cabinet and others | Mimic generation from a few demos | Isaac cameras | USD materials editable | **Native** | [BSD-3-Clause](https://github.com/isaac-sim/IsaacLab) | **Low.** Same robot and stack. |
| Isaac Lab Arena | Isaac Sim | v0.4.0 (alpha, "do not use in production"): 16 tasks incl. kitchen_pick_and_place, franka_put_and_close_door, put_item_in_fridge_and_close_door, peg_insert; scenes kitchen, packing_table, office_table, lightwheel farmhouse kitchen; embodiments Franka, GR1, G1, DROID, AgiBot | **None shipped.** XR teleoperation to HDF5, then Isaac Lab Mimic | Isaac cameras; camera intrinsics, extrinsics and policy-resolution mode | HDR and light-intensity variations | Native. Needs Isaac Lab 3.0.0 and **Isaac Sim 6.2.0**, driver ≥ 580 | [Apache-2.0](https://github.com/isaac-sim/IsaacLab-Arena) | Medium. Franka kitchen tasks fit, but it needs a newer Isaac Sim than ours and has no demonstrations. [Catalog](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/example_workflows/python_environment_catalog.html) |

Measurement datasets, not environments: [TransCG](https://arxiv.org/abs/2202.08471) (transparent-object depth, RA-L 2022), [DSEC](https://arxiv.org/abs/2103.06011) (event and stereo driving, RA-L 2021), and Kalra et al., CVPR 2020, on polarization cues for transparent objects. Use them to sanity-check sensor statistics, not for policy training.

### Task-to-sensor hypotheses

| Task condition | Why RGB may fail | Candidate sensor | Effects that must be simulated | Test | Confounds |
|---|---|---|---|---|---|
| Camouflaged or glossy object | Low color contrast | Polarization | Fresnel, roughness, polarized transport | Paired RGB vs RGB+pol at matched spp | Material choice made to favor the sensor |
| Transparent object | Background shows through | Polarization, iToF | Refraction, multipath, transmission | Success and depth error | Unrealistic IOR |
| Dim scene | Shot and read noise | Events, iToF | Exposure, noise, active illumination | Lux sweep | Exposure control |
| Fast motion | Blur between 2.5 Hz observations | Events, IMU | Subframes, motion blur | Speed sweep | Observation rate |
| Textureless surface | No features for stereo | iToF | Phase noise, flying pixels | Depth MAE and success | Ambient light |
| Clutter and occlusion | Ambiguous depth | Stereo, iToF | Occlusion, matching | Success by occlusion level | Viewpoint |

**Recommended expansion.** First, an **Isaac Lab Franka cube stack** with the same robot, a native scene and demonstrations from Mimic. Change only material gloss or transparency at fixed geometry, giving a physically motivated case for polarization or iToF. Second, use RoboCasa365 kitchens for scene generalization once conversion cost is known. Keep Kitchen1 Push-T as the development task.

## P3.6 — Frontier model feasibility (D10)

| Transcript name | Most likely identity | Evidence | Access | Fit |
|---|---|---|---|---|
| "ChatGPT Skydive" | **OpenAI Skydive**, a computer-control mode in the ChatGPT macOS app, reported as announced December 14, 2026 and running on GPT-6.1 Terra | Secondary coverage, e.g. [MacStories](https://www.macstories.net/stories/openais-skydive-redefines-computer-use-again/) and [TestingCatalog](https://www.testingcatalog.com/openai-launches-skydive-for-real-time-computer-use-on-mac/). Primary OpenAI page not opened. Speed claims are OpenAI's own. | Pro and business tiers on macOS. Windows promised. | **GUI control.** Would need a Mac viewing a simulator window. Not a robot policy. |
| "Astra / Astro / Ashra" | Possibly **Google DeepMind Project Astra**, a research-prototype assistant | [Official page](https://deepmind.google/technologies/project-astra/): trusted testers and waitlist, Android and glasses | Not publicly available | Unresolved. The robotics-specific alternative is **Gemini Robotics-ER 1.5**, a [preview in the Gemini API](https://ai.google.dev/gemini-api/docs/models/gemini-robotics-er-1.5-preview) with image input, 2D points and function calling. |

**GUI requirement.** Skydive operates a desktop GUI. A Gemini-style API model would need no GUI: send rendered RGB plus a colorized iToF depth image and parse structured actions. **Blocked items:** this host runs Linux, Skydive requires macOS, and API use would send research images to an external service. Both need the researcher's authorization and an account. **Proposed trial:** 10 Push-T steps with RGB, then RGB plus a visualized iToF map. Record action validity, steps to contact, latency and failure modes. Confirm the transcript's intended model with George first.

## P3.7 — Meeting package

Seven slides: [PPTX](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/visionsim-rl.pptx) · [PDF](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/visionsim-rl.pdf) · [builder](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/build.py) (`uv run --with python-pptx python build.py` in that folder). Slides map to the table in [meeting answers](meeting-answers.md#where-each-meeting-answer-lives).

## Exit gate status

| Gate item | Status |
|---|---|
| Primary-source review | **Done.** Proceedings sweep and full reads of PolaRiS, RobotArena∞ 360, arXiv 2603.22876, GS-Playground and EVIS. A manual title-list pass is optional. |
| Research gap | **Done.** Still open after the sweep (four points above) |
| Recommended algorithm | **Done.** Ablations + random baseline, then constrained noisy BO. Margin options quantified by the power table; the choice is the team's. |
| Policy and benchmark tables | **Done.** Forward latency measured for ACT, Diffusion and SmolVLA; others are attributed published figures. Isaac Lab Arena catalog checked. |
| Frontier feasibility | **Skipped** by the researcher's instruction. Identity partly resolved; trial blocked on platform and authorization. |
| Twelve-deliverable tracker | [meeting-answers.md](meeting-answers.md) |
