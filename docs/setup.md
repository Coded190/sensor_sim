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

## Isaac Sim

The physics commands (`smoke`, `collect`, `eval`) re-execute themselves under
Isaac Sim's own interpreter. Point the code at it with **one** of:

```bash
export SENSOR_SIM_ISAAC_VENV=/path/to/isaacsim-venv        # pip-installed Isaac Sim (Python 3.11)
export SENSOR_SIM_ISAAC=/path/to/isaac-sim/python.sh       # binary Isaac Sim install
```

Check it with `scripts/with_isaac.sh --print-env`, then run
`uv run sensor-sim smoke --config configs/smoke.yaml`.

The pip-distributed Isaac setup uses its own Python 3.11 environment. The
versions below match the lab machine used for verification.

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
(`scripts/policy/smolvla_worker.py`). Point `SENSOR_SIM_LEROBOT_PYTHON` at that
environment's interpreter. Fine-tune with
`$SENSOR_SIM_LEROBOT_PYTHON scripts/policy/train_smolvla.py --run-dir RUN --scene kitchen1`.

## Blender

Only the scene authoring commands need Blender. Unpack Blender 4.5.9 to
`tools/blender-4.5.9-linux-x64/` (gitignored) or set `SENSOR_SIM_BLENDER`.

## Environment variables

`src/sensor_sim/paths.py` is the only code that reads them; its docstring is the
reference. The common ones:

| Variable | Default | Purpose |
|---|---|---|
| `SENSOR_SIM_OUTPUT_DIR` | `outputs/` | run directories |
| `SENSOR_SIM_RESULTS_DIR` | unset | where `publish-run` copies finished runs |
| `SENSOR_SIM_CACHE_DIR` | `~/.cache/sensor_sim` | regenerable caches |
| `SENSOR_SIM_ISAAC_VENV` / `SENSOR_SIM_ISAAC` | unset | Isaac Sim interpreter |
| `SENSOR_SIM_BLENDER` | `tools/blender-4.5.9-linux-x64/blender` | Blender |
| `SENSOR_SIM_DATA_DIR` | `data/` | robot descriptions and scene inputs |
| `SENSOR_SIM_PANDA_URDF` | Panda URDF under `data/robots/` | override the Panda description |
| `SENSOR_SIM_VISIONSIM` | `third_party/visionsim` | VisionSIM source tree |
| `SENSOR_SIM_MITSUBA_SRC` | `third_party/mitsuba3` | Mitsuba source tree for the patch check |
| `SENSOR_SIM_MITSUBA_PY311` | `~/.cache/sensor_sim/mitsuba-reuse-graph-cp311` | patched Mitsuba for Isaac's Python 3.11 |
| `SENSOR_SIM_LEROBOT_PYTHON` | `~/moore/lerobot/.venv/bin/python` | LeRobot interpreter for the SmolVLA worker |

## Lab machines (CIRP lab NAS)

Keep run outputs off the nearly full system disk. Add to `~/.bashrc`:

```bash
export SENSOR_SIM_OUTPUT_DIR=/mnt/scratch/$USER/sensor-sim/runs              # no snapshots, may be cleaned
export SENSOR_SIM_RESULTS_DIR=/mnt/hologram/projects/sensor-sim/results      # snapshotted nightly
export SENSOR_SIM_ISAAC_VENV=/path/to/your/isaacsim-venv
```

- Runs in progress (episodes, checkpoints, logs) live on scratch. Copy finished
  runs with `make publish-run RUN=<run dir>`: it uses `rsync -rlt` (the NAS cannot
  keep file owners). It copies the report directory, final checkpoints, and
  run metadata, then checks that a second sync has nothing to copy.
- Never leave the only copy of a result on scratch.
- Names on the NAS are lowercase-with-hyphens; follow `/mnt/hologram/AGENTS.md`.
- Data from workflows removed in December 2026 is packed under
  `/mnt/hologram/projects/sensor-sim/legacy/pre-refactor-2026-12/` (see its README).

## Troubleshooting

| Message | Cause |
|---|---|
| `reason=reuse_graph_unavailable` | Mitsuba was not built from `third_party/mitsuba3`; run `uv sync --locked` |
| `Isaac Sim is not configured` | set `SENSOR_SIM_ISAAC_VENV` or `SENSOR_SIM_ISAAC` |
| `reason=scene_bundle_missing` | the room has no `bundle/`; run `sensor-sim scenes export --scenes <room>` |
| `Blender not found` | set `SENSOR_SIM_BLENDER` |
