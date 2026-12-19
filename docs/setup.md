# Machine setup

## Requirements

| | Version | Notes |
|---|---|---|
| OS | Linux x86_64 | the lockfile targets only this platform |
| GPU | NVIDIA, CUDA 13.x driver | Mitsuba's `cuda_ad_spectral_polarized` variant and torch (cu132) |
| Python | 3.12 | managed by [uv](https://docs.astral.sh/uv/) |
| Compiler | GCC 13+, CMake, Ninja | builds the patched Mitsuba from `third_party/mitsuba3` |
| Isaac Sim | 5.1, pip install in a Python 3.11 venv | only for commands that step physics |
| Isaac Lab | 2.3.0 | install alongside Isaac Sim or use `.vendor/isaaclab` for a source checkout |
| Blender | 4.5.9 | only for `sensor-sim scenes ...` |
| Disk | ~30 GB | build, caches; run outputs go to `SENSOR_SIM_OUTPUT_DIR` |

## Install

```bash
git clone https://github.com/Coded190/sensor_sim.git && cd sensor_sim
bash scripts/setup/install_forks.sh   # apply the Mitsuba and VisionSIM patches (idempotent)
uv sync --locked                      # builds the patched Mitsuba (20-40 min the first time)
uv run pre-commit install             # optional: lint on every commit
uv run pytest -m "not gpu and not isaac and not blender and not data"
```

`uv sync` installs `third_party/mitsuba3` and `third_party/visionsim` as
editable packages. Both trees are committed with their patches applied; the
patches are also kept as `third_party/*.patch` so they can be re-applied to a
fresh upstream checkout (see `scripts/setup/install_mitsuba_fork.sh`).

## New machine

These steps take a fresh Linux machine with an NVIDIA GPU to a running grid. Every input the experiment needs is tracked in git: scene bundles, placement, lighting, materials and the Panda description, about 20 MB. Blender, its `.blend` files and old runs are not tracked or needed. Caches rebuild themselves.

1. **System prerequisites.**
   - NVIDIA driver 580 or newer. The project's torch is built for CUDA 13.
   - [uv](https://docs.astral.sh/uv/), git, GCC 13+, CMake and Ninja.
   - About 30 GB free for builds and environments, plus 60 GB or more for the run.
2. **Code and the project environment.** `uv sync` builds the patched Mitsuba, 20–40 min the first time.
   ```bash
   git clone https://github.com/Coded190/sensor_sim.git && cd sensor_sim
   bash scripts/setup/install_forks.sh
   uv sync --locked
   ```
3. **Isaac Sim.** This takes about 20 GB of downloads, plus a Mitsuba build for Python 3.11.
   ```bash
   scripts/setup/install_isaac.sh       # makes .venv-isaac, which sensor_sim finds by itself
   ```
4. **LeRobot, for SmolVLA.** The script also downloads `lerobot/smolvla_base` and its VLM backbone. Set `HF_HOME` in `.env` first to keep them off a small home disk. sensor_sim finds `.venv-lerobot` by itself.
   ```bash
   scripts/setup/install_lerobot.sh
   ```
5. **Settings of this machine.** Optional; without them, runs go to `outputs/` in the repository. Put `SENSOR_SIM_OUTPUT_DIR` on a large disk:
   ```bash
   cp .env.example .env     # then edit; git ignores .env
   ```
6. **Check.**
   ```bash
   uv run python scripts/setup/check_machine.py
   make test
   make smoke
   ```
   `check_machine.py` should print `event=check_machine failed=0`. It checks:
   - the driver, and whether torch was built for the GPU's architecture;
   - the patched Mitsuba;
   - the Isaac and LeRobot imports, and the cached SmolVLA weights;
   - disk, RAM and CPU.
7. **Run.**
   ```bash
   scripts/experiments/kitchen1_grid.sh --share 1 --dry-run
   scripts/experiments/kitchen1_grid.sh --share 1        # or --share 2 on a second machine
   ```
   See [`docs/experiments/kitchen1-push-t-preliminary.md`](experiments/kitchen1-push-t-preliminary.md) for what it runs, how long it takes, and how it uses the GPU.

GPU architecture coverage:

| Environment | torch build | Architectures |
|---|---|---|
| Project | torch 2.15 cu132 | sm_75–sm_120 (RTX 20xx through Blackwell) |
| LeRobot | torch 2.10 cu128 | sm_75–sm_120 |
| Isaac | torch 2.7 cu128 | sm_75–sm_120 |

Mitsuba compiles its kernels for the GPU at run time. An RTX 6000 Ada (sm_89) and an RTX PRO 6000 Blackwell (sm_120) are both covered.

## Isaac Sim

The physics commands (`smoke`, `collect`, `eval`) re-execute themselves under
Isaac Sim's own interpreter. They find `.venv-isaac` by themselves. For an install elsewhere, put **one** of these in `.env`:

```bash
SENSOR_SIM_ISAAC_VENV=/path/to/isaacsim-venv        # pip-installed Isaac Sim (Python 3.11)
SENSOR_SIM_ISAAC=/path/to/isaac-sim/python.sh       # binary Isaac Sim install
```

Check it with `scripts/with_isaac.sh --print-env`, then run
`uv run sensor-sim smoke --config configs/smoke.yaml`.

The pip-distributed Isaac setup uses its own Python 3.11 environment.
`scripts/setup/install_isaac.sh` builds it with the versions frozen from the lab
machine (`scripts/setup/isaac-constraints.txt`). The manual equivalent:

```bash
uv venv --python 3.11 /path/to/isaacsim-venv
uv pip install --python /path/to/isaacsim-venv/bin/python \
  --extra-index-url https://pypi.nvidia.com 'isaacsim[all]==5.1.0' 'isaaclab==2.3.0' \
  'mitsuba==3.9.1' pyyaml
```

For an Isaac Lab source checkout, place its `source/isaaclab` directory at
`.vendor/isaaclab` so the launcher can import the package. The project virtual
environment targets Python 3.12. The Isaac launcher permits the Python 3.11
Mitsuba wheel for compatibility. Computation-graph reuse requires the patched
build. Build it for Isaac's Python once:

```bash
SENSOR_SIM_ISAAC_VENV=/path/to/isaacsim-venv scripts/setup/build_mitsuba_py311.sh
```

The script builds a cp311 wheel from `third_party/mitsuba3` and installs it,
with `drjit==1.5.0`, into `SENSOR_SIM_MITSUBA_PY311`. The launcher puts that
folder ahead of Isaac's site-packages. Without it, the launcher falls back to
the PyPI wheel, which re-traces every render (about 7 s per render at 512×288).

## LeRobot (SmolVLA only)

SmolVLA runs in a separate LeRobot 0.5 environment, in a subprocess worker
(`scripts/policy/smolvla_worker.py`). `scripts/setup/install_lerobot.sh` creates
it at `.venv-lerobot`, pinned by `scripts/setup/lerobot-requirements.txt` and
LeRobot commit `9bc2df80`. For an environment elsewhere, point
`SENSOR_SIM_LEROBOT_PYTHON` at its interpreter. Fine-tune with
`$SENSOR_SIM_LEROBOT_PYTHON scripts/policy/train_smolvla.py --run-dir RUN --scene kitchen1`.

## Blender

Only the scene authoring commands need Blender. Unpack Blender 4.5.9 to
`tools/blender-4.5.9-linux-x64/` (gitignored) or set `SENSOR_SIM_BLENDER`.

## Environment variables

Set them in the shell or in `.env` at the top of the repository (template: `.env.example`).
The shell wins over `.env`. `src/sensor_sim/paths.py` is the only Python code that reads the
paths, and its docstring is the reference; the setup scripts read `.env` through
`scripts/setup/env.sh`.

Code, configs and scene records never contain one machine's folders. `tests/test_paths.py` fails
if a tracked file does. The common variables:

| Variable | Default | Purpose |
|---|---|---|
| `SENSOR_SIM_OUTPUT_DIR` | `outputs/` | run directories |
| `SENSOR_SIM_RESULTS_DIR` | unset | where `publish-run` copies finished runs |
| `SENSOR_SIM_CACHE_DIR` | `$XDG_CACHE_HOME/sensor_sim`, else `~/.cache/sensor_sim` | regenerable caches |
| `SENSOR_SIM_ISAAC_VENV` / `SENSOR_SIM_ISAAC` | `.venv-isaac` / unset | Isaac Sim interpreter |
| `SENSOR_SIM_BLENDER` | `tools/blender-4.5.9-linux-x64/blender` | Blender |
| `SENSOR_SIM_DATA_DIR` | `data/` | robot descriptions and scene inputs |
| `SENSOR_SIM_PANDA_URDF` | Panda URDF under `data/robots/` | override the Panda description |
| `SENSOR_SIM_VISIONSIM` | `third_party/visionsim` | VisionSIM source tree |
| `SENSOR_SIM_MITSUBA_SRC` | `third_party/mitsuba3` | Mitsuba source tree for the patch check |
| `SENSOR_SIM_MITSUBA_PY311` | `~/.cache/sensor_sim/mitsuba-reuse-graph-cp311` | patched Mitsuba for Isaac's Python 3.11 |
| `SENSOR_SIM_LEROBOT_PYTHON` | `.venv-lerobot/bin/python` | LeRobot interpreter for the SmolVLA worker |
| `SENSOR_SIM_GRID_CPU_SLOTS` / `SENSOR_SIM_GRID_JOBS_PER_GPU` / `SENSOR_SIM_GRID_GPU_FRACTION` | logical CPUs / 12 / 0.90 | how many grid jobs run at once; they change the speed, never the results. `scripts/experiments/tune_jobs.py` measures the number of jobs per GPU |

## Lab machines (CIRP lab NAS)

Keep run outputs off the nearly full system disk. Put in `.env`:

```bash
SENSOR_SIM_OUTPUT_DIR=/mnt/scratch/$USER/sensor-sim/runs
SENSOR_SIM_RESULTS_DIR=/mnt/hologram/projects/sensor-sim/results
SENSOR_SIM_ISAAC_VENV=/path/to/your/isaacsim-venv
```

- Scratch has no snapshots and may be cleaned. Hologram is snapshotted nightly.
- Keep running jobs on scratch. Use the [ACT release and restore procedure](act-publication.md)
  to check a finished run with `publish-run --dry-run` and stage a verified immutable package.
  The experiment owns its plans separately from the run packages.
- Never leave the only copy of a result on scratch.
- Names on the NAS are lowercase-with-hyphens; follow `/mnt/hologram/AGENTS.md`.
- Data from workflows removed in December 2026 is packed under
  `/mnt/hologram/projects/sensor-sim/legacy/pre-refactor-2026-12/` (see its README).

### Updating a grid on Speckle

Check the run's `grid/start.sh` before restarting. The one-seed launcher used
`~/sensor_sim_grid` for the grid and `~/sensor_sim/third_party/visionsim` for
`SENSOR_SIM_VISIONSIM`. If you reuse that split, update both checkouts to the
same revision while the grid is stopped. The event emulator changed in `87d5f90`.

`--same-as` checks the committed files in the grid checkout. It cannot detect
an older external VisionSIM. Compare the emulator files before launching.
From the grid checkout, this command should produce no output.

```bash
cmp third_party/visionsim/visionsim/emulate/dvs/v2e/emulator.py \
    ~/sensor_sim/third_party/visionsim/visionsim/emulate/dvs/v2e/emulator.py
```

## Troubleshooting

| Message | Cause |
|---|---|
| `reason=reuse_graph_unavailable` | Mitsuba was not built from `third_party/mitsuba3`; run `uv sync --locked` |
| `Isaac Sim is not configured` | run `scripts/setup/install_isaac.sh`, or set `SENSOR_SIM_ISAAC_VENV` or `SENSOR_SIM_ISAAC` |
| `reason=scene_bundle_missing` | the room has no `bundle/`; run `sensor-sim scenes export --scenes <room>` |
| `Blender not found` | set `SENSOR_SIM_BLENDER` |
