# sensor_sim

Closed-loop robot policy learning with physically rendered versus approximate sensors.

A Franka Panda in Isaac Sim pushes a T-shaped block to a goal in three furnished
rooms. Each control step, the wrist sensors (polarization, stereo, iToF, event
camera, IMU) are rendered from the same physics snapshot twice: physically, with
Mitsuba 3 and VisionSIM, and with cheap approximations. ACT, Diffusion and
SmolVLA policies trained on either stack are evaluated in closed loop, and a report compares their accuracy,
the gain from each sensor over RGB alone, and whether the sensors keep up with
20 Hz control.

Robots, physics backends, scene sources, sensor backends, tasks and policies are
each chosen by name in an experiment config and can be extended without editing
the rest of the code ([docs/extending.md](docs/extending.md)).

## Requirements

- Linux x86_64 with an NVIDIA GPU (CUDA 13 driver)
- [uv](https://docs.astral.sh/uv/); Python 3.12 is installed by uv
- GCC 13+, CMake and Ninja, to build the patched Mitsuba in `third_party/`
- Isaac Sim in its own Python 3.11 venv, for commands that step physics
- Blender 4.5.9, only to author or re-export scenes

Details, environment variables and lab-machine settings: [docs/setup.md](docs/setup.md).

## Install

```bash
git clone https://github.com/Coded190/sensor_sim.git && cd sensor_sim
bash scripts/setup/install_forks.sh     # check/apply the Mitsuba and VisionSIM patches
uv sync --locked                        # builds the patched Mitsuba on first run
scripts/setup/install_isaac.sh          # Isaac Sim in .venv-isaac; for another path see .env.example
uv run sensor-sim list                  # registered robots, backends, sensors, tasks, policies
make test                               # CPU tests
```

## Quickstart

```bash
make smoke                                          # 80 scripted steps in kitchen1 under Isaac, 1 spp
uv run sensor-sim sensors check --scenes kitchen1   # one film per sensor, no physics

# A minutes-long end-to-end run on one room:
uv run sensor-sim collect --config configs/smoke.yaml
uv run sensor-sim train   --config configs/smoke.yaml
uv run sensor-sim eval    --config configs/smoke.yaml
uv run sensor-sim report  --config configs/smoke.yaml
```

Each command prints `event=run_dir path=...`. `collect` starts a new run
directory; `train`, `eval` and `report` reuse the latest run of the same
experiment unless `--run-dir` is given.

## Command line

| Command | What it does | Steps physics |
|---|---|---|
| `sensor-sim list` | list registered components | |
| `sensor-sim scenes build\|read\|export\|fit-check` | author a room in Blender and write its scene bundle | |
| `sensor-sim sensors check` | render every sensor once for a static pose | |
| `sensor-sim smoke` | 80 scripted steps at 1 spp; checks every sensor, the stream, and that the T rests after settle and only moves under hand contact | yes |
| `sensor-sim collect` | expert episodes, both sensor stacks per step | yes |
| `sensor-sim train` | train the policy for one sensor condition and stack | |
| `sensor-sim eval` | closed-loop evaluation with a continuous sensor stream | yes |
| `sensor-sim report` | latency, physical-vs-approximate and sensor-gain tables and charts | |
| `sensor-sim profile` | time sensors, policy forwards and chunk budgets; flamegraphs ([docs/profiling.md](docs/profiling.md)) | yes |
| `sensor-sim publish-run` | copy a finished run to `SENSOR_SIM_RESULTS_DIR` | |

Common options include `--config FILE`, repeatable `--set key=value` such as
`--set training.steps=500`, `--scenes a,b`, `--backend NAME`, `--seed N`,
`--output-dir DIR`, `--run-dir DIR`, and `--log-level LEVEL`.

`train` and `eval` also take `--condition` and `--version {physical,approximate}` (`fast` is still accepted as the old name of approximate).
Commands that step physics re-run themselves under Isaac Sim's Python.

Configs live in `configs/`: `experiments/place-t-sensor-comparison.yaml` is the
default and lists every setting; `smoke.yaml` is a small end-to-end run.
Unknown keys are an error.

## Data and outputs

```
data/robots/franka_description/   Panda URDF and meshes (Apache-2.0, unmodified)
data/scenes/<room>/               placement.json, bundle/ (manifest + PLY), layout_mesh/, arm_fit.json
                                  room.blend and setup.blend are local authoring inputs
outputs/<experiment>/<run-id>/    one run: run.json, config.yaml, episodes/, checkpoints/,
                                  eval/, traces/, timelines/, checks/, frames/, report/
```

`<run-id>` is `YYYYMMDD-HHMMSS-<git short sha>`. `run.json` records the git
commit (and whether the tree was dirty), the resolved config, library versions
and every command run in that directory. Run outputs are not committed; set
`SENSOR_SIM_OUTPUT_DIR` to keep them off the system disk.

## Reproducing the sensor comparison

The experiment, its metrics and the full-scale settings are described in
[docs/experiments/place-t-sensor-comparison.md](docs/experiments/place-t-sensor-comparison.md):

```bash
uv run sensor-sim collect
for condition in s0_rgb stokes stereo imu itof events stereo_imu all; do
  for version in physical approximate; do
    uv run sensor-sim train --condition $condition --version $version
    uv run sensor-sim eval  --condition $condition --version $version
  done
done
uv run sensor-sim report
```

## Development

```bash
uv sync --locked --group dev
uv run pre-commit install
make lint typecheck test check-patches
```

- Code: `src/sensor_sim/` (overview in [docs/architecture.md](docs/architecture.md)).
- Tests: `tests/`. Tests that need a GPU, Isaac, Blender or local data are marked
  (`gpu`, `isaac`, `blender`, `data`) and skip with a reason when it is missing.
  CI runs lint, pyright and the CPU tests.
- `tests/test_report_golden.py` pins the report to output recorded before the
  December 2026 refactor; `tests/test_contracts.py` checks every registered component.
- `third_party/mitsuba3` and `third_party/visionsim` are vendored with patches
  applied; the patches are also in `third_party/*.patch`. Edit a vendored file
  only together with its patch.
- Commit messages: one imperative sentence that says why. Agent rules: [AGENTS.md](AGENTS.md).

## History

In December 2026 the repository was reduced to this closed loop and reorganized.
Scene generation (Infinigen, tabletop and indoor generators, asset
qualification), the polarization film experiments, the diffusion and SmolVLA
policies, and the archived scripts were removed. They are at git tag
`pre-refactor-2026-12`; their generated data is archived on the lab NAS
(`/mnt/hologram/projects/sensor-sim/legacy/`). Diffusion and SmolVLA were later
restored under `src/sensor_sim/policies/` for the timing profile.

| Before | Now |
|---|---|
| Scripted kitchen1 smoke | `uv run sensor-sim smoke --scenes kitchen1` / `make smoke` |
| `run_closed_loop.py collect\|train\|eval` | `sensor-sim collect\|train\|eval` |
| Report generation and plotting scripts | `sensor-sim report` |
| `run_closed_loop.py sensors` | `sensor-sim sensors check` |
| `run_closed_loop.py export-bundles` | `sensor-sim scenes export` |
| `build_place_setup.py`, `read_place_setup.py`, `render_fit_gate.py` | `sensor-sim scenes build`, `scenes read`, `scenes fit-check` |
| `reports/rss_place_t/...` | `data/scenes/<room>/` (inputs), `outputs/` (results) |
| Latency, physical versus approximate, and sensor gain metrics | `latency.json` / `physical_vs_approximate.json` / `sensor_gain.json` |
| `grid`, `contact-probe`, diffusion, SmolVLA, `phase0`–`phase4`, `film-*`, `scene-gen` | removed (tag `pre-refactor-2026-12`) |
