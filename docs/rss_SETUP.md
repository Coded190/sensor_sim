# RSS place_t machine setup

## Required

1. **Forks:** `bash scripts/setup/install_forks.sh` then `uv sync`. Sources are editable under `third_party/mitsuba3` and `third_party/visionsim` (see `pyproject.toml`).
2. **Isaac Sim:** `scripts/policy/with_isaac.sh` defaults to `scripts/setup/isaac_python.sh`, which uses the on-disk Isaac venv at `../moore/isaac_so_arm101/.venv` (override with `SENSOR_SIM_ISAAC` or `SENSOR_SIM_ISAAC_VENV`). Do not download a second Isaac into this repo.
3. **Isaac Lab:** populate `.vendor/isaaclab` (gitignored). `scripts/policy/with_isaac.sh` prepends it to `PYTHONPATH`.
4. **Blender 5.0.1:** unpack under `tools/blender-5.0.1-linux-x64/` (gitignored), or set `SENSOR_SIM_BLENDER`.

## Optional env

| Variable | Purpose |
|----------|---------|
| `SENSOR_SIM_VISIONSIM` | Override VisionSim root (default `third_party/visionsim`) |
| `SENSOR_SIM_PANDA_URDF` | Override Panda URDF (else derived from `SENSOR_SIM_ISAAC`) |
| `SENSOR_SIM_LEROBOT_PYTHON` | SmolVLA worker interpreter |
| `SENSOR_SIM_SO101_URDF` / `SENSOR_SIM_SO101_CONFIG` | SO-ARM101 paths for archived/task tooling |
| `INFINIGEN_INDOORS_ROOT` / `INFINIGEN_INDOORS_PYTHON` | Infinigen indoors install |

## Tests

RSS unit tests that load the Panda URDF need `SENSOR_SIM_ISAAC` (or `SENSOR_SIM_PANDA_URDF`) set:

```bash
export SENSOR_SIM_ISAAC=/path/to/isaacsim/python.sh
PYTHONPATH=src .venv/bin/python -m pytest tests/test_closed_loop.py tests/test_rss_gates.py -q
```

Isaac smoke still requires Kit via `make rss-smoke`.

## GPU notes

Policy training cells are light (~1 GiB class for matrix ACT). Mitsuba Stokes wrist renders dominate VRAM. Pin with `CUDA_VISIBLE_DEVICES`.

## Reports layout

See [reports/rss_place_t/README.md](../reports/rss_place_t/README.md). Large collect/train/eval trees stay on disk but are gitignored.
