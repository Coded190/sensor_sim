# Profiling sensors against real-time budgets

`sensor-sim profile` measures how long each wrist sensor takes to produce a
fast and a physical measurement. It compares those times with the time the
control loop allows. The task is `place_t` (push-T), and the policies are ACT,
Diffusion and SmolVLA.

```bash
export SENSOR_SIM_ISAAC_VENV=/path/to/isaacsim-venv
uv run sensor-sim profile --config configs/experiments/place-t-profile.yaml
uv run sensor-sim profile --config configs/experiments/place-t-profile.yaml --backend fake --tools spans,torch
uv run sensor-sim profile --config configs/experiments/place-t-profile.yaml --report-only
```

The command profiles the latest run for the config. It loads that run's
checkpoints from `checkpoints/kitchen1/<version>/<condition>/<policy>/`. If a
checkpoint is missing, it profiles an untrained policy and sets
`profile_trained: false`. Forward time does not depend on the weights.

Give the profile exclusive use of the GPU. A concurrent `collect` or `train`
run inflates every render and forward time.

## Budgets

The repo clock (`src/sensor_sim/envs/timing.py`) sets the primary yardstick.

| Symbol | Meaning | Value |
|---|---|---|
| `T_phys` | one physics tick. This is simulator cost, not a real-time target | 2 ms (500 Hz) |
| `T_step` | one action plays out | 50 ms (20 Hz) |
| `T_chunk` | one executed chunk, `Ta × T_step`, with Ta = 8 for every policy | 400 ms |
| `T_fwd_budget` | forward time allowed once the observation is ready | 50 ms |

Measured quantities. Each is reported as median, p95 and p99.

| Symbol | What is timed |
|---|---|
| `T_sense(s, v)` | one measurement of sensor `s` in version `v`, standalone: its Mitsuba renders (+ OptiX denoise and EXR write for polarization) + its encode (VisionSIM iToF taps, v2e events, IMU emulation, or the fast model) + any render it reads. Physical iToF reads the RGB render; fast polarization and fast iToF read the fast RGB render |
| `T_sense_stack(v)` | every render of version `v` once, every encode, and the pack/resize to the 128×128 policy image. The renders run serially on one GPU, so this is a sum. It is less than the sum of the `T_sense` rows because shared renders count once |
| `T_rgb` | what an RGB-only platform pays: the plain centre-view render plus pack |
| `T_obs(p)` | `observation_batch`: measurement → tensors on the device |
| `T_fwd(p)` | `predict_action_chunk`, CUDA-synchronized. Diffusion reports each of its 8 denoising steps. SmolVLA splits into worker preprocess, forward and postprocess, and IPC |
| `T_act` | `env.step`: exactly 25 physics ticks (50 ms of simulated time) plus the controller |

Gap metrics:

- **Synchronous stall**: `T_sense_stack + T_obs + T_fwd`. The robot holds still for this long at every chunk boundary.
- **Asynchronous headroom**: `T_chunk − (T_sense_stack + T_obs + T_fwd)`. If this is negative, the action queue empties before the next chunk is ready.
- **Budget multiple**: `T_sense(s, physical) / T_step` and `/ T_chunk`. The charts label each bar with this multiple, e.g. "×12".
- **Closed loop**: observation age, replan stall, and real-time factor (`sim time / wall time`). Simulated time is read from the physics clock. These come from the streamed eval loop.

The isolated phase answers the real-time question. Read the closed-loop charts
as simulator throughput, and the chunk-budget charts as the sensing gap.

Profiles recorded before 2026-12-11 used a step that ran until the hand reached
its target, up to 2.2 s of simulated time per action. Their replan stalls look
small because sensing finished during those long steps. Do not compare their
closed-loop rows with later runs.

Profiles recorded before the shared-render change (2026-12-11, evening) charged
physical RGB the whole polarization render (Stokes, denoise, EXR write), rendered
the centre view a second time for iToF, and rendered it twice at 1 spp for fast
polarization and fast iToF. Their iToF taps carried no phase and their physical
events were mostly noise. See [sensors.md](sensors.md).
In the spans pass, every physical `mi.render` was also 50–95 ms faster after that
change (polarization 174 → 98 ms). Nsight does not show this: in the snapshots
whose kernels it recorded, both versions took the same wall time (113 and 111 ms)
and the same GPU time (110 and 109 ms). The cause is unknown. Compare render times
only between runs of the same code.

GPU utilization in reports made before 2026-12-13 is wrong. Nsight stopped
recording kernels at about 72 s of a 96 s run, and the chart counted the later
stages as 0 % busy. It also counted nested ranges more than once. In the recorded snapshots the GPU was busy for 97–99 % of each
physical `mi.render`. The chart now drops stages that end after the last recorded
kernel. Profile one policy in the `nsys` pass: the kernels of SmolVLA fill the trace.

Published deployment rates are drawn as reference lines only. They are not
pass/fail criteria, and they were measured on other hardware.

| Policy | Published | Source |
|---|---|---|
| ACT | 50 Hz control; chunk k = 100; queried every step with temporal ensembling; about 0.01 s inference on an RTX 2080 Ti | [Zhao et al. 2023](https://arxiv.org/abs/2304.13705) |
| Diffusion Policy | 10 Hz real-robot policy; Ta = 8 best on most tasks; 10 DDIM steps take 0.1 s on an RTX 3080 | [Chi et al. 2023](https://arxiv.org/abs/2303.04137) |
| SmolVLA | chunk n = 50; 10 flow-matching steps; asynchronous inference. No control rate or latency is given | [Shukor et al. 2025](https://arxiv.org/abs/2506.01844) |
| Franka FCI | 1 kHz torque/impedance loop | Franka Control Interface documentation |

## Assumptions

- Every policy executes Ta = 8 actions per chunk at 20 Hz.
- ACT predicts 8 actions with one forward pass. It does not use temporal ensembling.
- Diffusion encodes the observation once per chunk, then runs 8 denoising passes of its noise head. It is a small in-repo model, not the paper's U-Net.
- SmolVLA (`lerobot/smolvla_base`, about 450M parameters) predicts its native 50 actions. The first 8 are executed. It sees only the wrist RGB image (the plain render) and state, so it is the RGB-only baseline. It runs in a LeRobot subprocess, and the time spent passing data over IPC is reported separately.
- Both stacks render at 32 spp (until 2026-12-13 the fast one rendered at 1 spp), on a 256×256 film (512×512 until 2026-12-13).
- Under Isaac, Mitsuba is the patched build with `reuse_graph`. Each spp and film size keeps its own recorded graph. `profile_summary.json` records the interpreter and whether graph reuse was active.

## Passes and tools

Each tool runs in its own child process, so one tool's overhead does not
distort another's numbers. The headline numbers come from the `spans` pass.

| Pass | Tool | Answers | Raw output |
|---|---|---|---|
| `spans` | in-repo span profiler (`utils/profiler.py`), with CUDA sync at span edges | exact wall time per stage | `raw/spans/**/spans.{json,collapsed}` |
| `torch` | `torch.profiler`, CPU + CUDA | which kernels make up each forward pass | `raw/torch/*.json` (Chrome trace), stacks, top-op tables |
| `pyspy` | `py-spy record --native --subprocesses` | where CPU time goes in Python and native code: Mitsuba tracing, VisionSIM NumPy, Isaac | `raw/pyspy/profile.txt` |
| `nsys` | Nsight Systems with NVTX ranges from the spans | how render, denoise and forward kernels share the GPU over time | `raw/nsys/*.nsys-rep` and CSVs |

On this machine `ptrace_scope` is 1. py-spy therefore launches the profiled
process as its child and does not attach to a running one. Open the Chrome
traces in [Perfetto](https://ui.perfetto.dev) and the `.nsys-rep` files in
Nsight Systems.

## Outputs

These files are written to `<run>/report/profile/`.

| File | Shows |
|---|---|
| `sensor_gap.png` | fast vs. physical time per sensor on a log axis, with `T_phys`, `T_fwd_budget`, `T_step` and `T_chunk` lines and the budget multiple on each bar |
| `policy_forward.png` | forward time per policy and observation stack against the 50 ms budget |
| `chunk_budget_<policy>.png` | sense + obs + forward for the RGB-only, fast and physical stacks against `T_chunk` and the published references |
| `realtime_timeline_<policy>_<version>.png` | closed-loop Gantt chart: lanes for `env.step`, policy, renders, and encode + pack (CPU). Gray marks wall time with no action executing |
| `realtime_closed_loop.png` | wall time per 50 ms of simulated time, per policy and stack |
| `flame_isolated_all.png`, `flame_<policy>_<version>.png`, `pyspy_flame.png`, `torch_flame_*.png` | icicle flamegraphs. Width is time and depth is the call stack |
| `gpu_timeline.png` | kernel intervals from nsys, colored by the NVTX range they ran under |
| `budgets.json`, `profile_summary.json`, `profile_summary.md` | every number behind the charts |

To read a flamegraph, look at the widest boxes near the bottom: those stages
cost the most. A box's self time is its width minus the width of its children.
