# sensor_sim

Mitsuba 3 sensor simulation for closed-loop robot learning. The reference experiment runs an ACT policy on a Franka Panda in Isaac Sim and compares physical and approximate sensors in kitchen1, diningroom, and ultramodern.

Start with [README.md](README.md) and [docs/setup.md](docs/setup.md).

## Commands

- `uv sync --locked` installs the project in a Python 3.12 environment. Use uv for dependencies.
- `uv run sensor-sim list` lists the registered components.
- `uv run pytest tests/test_<area>.py -q` runs a targeted check. `make test` runs the CPU suite.
- `make test-all` includes hardware tests. `uv run pytest -m gpu` selects GPU tests.
- `make lint typecheck` checks Ruff and Pyright.
- `make check-patches` checks the recorded changes against the vendored source.
- `make smoke` runs eighty scripted steps in kitchen1 under Isaac Sim.

Run the relevant tests and report any check that could not run.

## Layout

- `src/sensor_sim/cli` loads experiment configs and dispatches commands.
- `robots/`, `sim/`, `scenes/`, `sensors/`, `tasks/`, and `policies/` define registered components.
- `envs/`, `training/`, and `eval/` assemble the closed loop and produce checkpoints and reports.
- `configs/` holds the experiment and smoke settings. `data/scenes/` holds tracked bundles, placement, and layout meshes.
- `configs/registry/` holds the rendering, sensor and backend parameter registries. Register a new or changed parameter there and run `uv run pytest tests/test_registry.py`.
- `third_party/` holds patched Mitsuba and VisionSIM. Update the corresponding patch when editing a fork.

See [docs/architecture.md](docs/architecture.md) and [docs/extending.md](docs/extending.md) for component interfaces.

## Storage

| Data | Location |
|---|---|
| Generated runs and checkpoints | `SENSOR_SIM_OUTPUT_DIR`, defaults to `outputs/` |
| Finished reports and final checkpoints | `SENSOR_SIM_RESULTS_DIR`, set explicitly for publishing |
| Regenerable local caches | `SENSOR_SIM_CACHE_DIR`, defaults to `~/.cache/sensor_sim` |
| Lab storage rules | `/mnt/hologram/AGENTS.md` and `/mnt/scratch/AGENTS.md` |

Settings of one machine go in `.env` (template `.env.example`), never in code, configs or data. See [docs/setup.md](docs/setup.md) for `SENSOR_SIM_ISAAC`, `SENSOR_SIM_ISAAC_VENV`, `SENSOR_SIM_DATA_DIR`, `SENSOR_SIM_PANDA_URDF`, `SENSOR_SIM_BLENDER`, `SENSOR_SIM_VISIONSIM`, and `SENSOR_SIM_MITSUBA_SRC`.

## Git and writing

Keep generated output, datasets, local review files, tools, and Blender files out of git. Check `git status` before committing. Use one imperative sentence ending with a period for each commit message. State why the change exists.

Write short, concrete sentences. Give values with units. Identify what was measured and what was assumed.

## VisionSim-RL meeting follow-up

For work related to the December 17 experiment, read and update [meeting answers](docs/experiments/2026-12-17-visionsim-rl/meeting-answers.md) and its linked progress log when a finding, test or decision changes. Keep the original specification intact.
