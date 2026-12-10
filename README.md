# sensor_sim

Primary workflow: **RSS Push-T / `place_t` closed loop** (Franka, kitchen1 / diningroom / ultramodern, ACT + diffusion, physical vs fast sensors).

Secondary: `uv run scene-gen` for more Mitsuba dataset samples.

Foundation: polarization phases / film / patched Mitsuba — see [docs/foundation_polarization.md](docs/foundation_polarization.md).

## Quickstart (RSS)

```bash
bash scripts/setup/install_forks.sh   # third_party/mitsuba3 + third_party/visionsim
uv sync
# optional: export SENSOR_SIM_ISAAC=/path/to/isaacsim/python.sh
# default Isaac: scripts/setup/isaac_python.sh → ../moore/isaac_so_arm101/.venv
# optional: export SENSOR_SIM_BLENDER=/path/to/blender
# optional: export SENSOR_SIM_VISIONSIM=$PWD/third_party/visionsim
make test
make rss-smoke
```

On-disk Isaac (no in-repo download). Blender defaults to `tools/blender-5.0.1-linux-x64/blender` (gitignored tarball). Full machine setup: [docs/rss_SETUP.md](docs/rss_SETUP.md).

### Call chain

```
scripts/policy/with_isaac.sh \
  scripts/policy/run_closed_loop.py smoke --scenes kitchen1
  → run_closed_loop.main
  → sensor_sim.policy.closed_loop
  → IsaacFrankaEnv.packet
  → mitsuba_snapshot / render_wrist_products
  → sensors + PolicyNet.sample_chunk
  → integrate_action → IsaacFrankaEnv.step
```

Scene prep: `read_place_setup.py` → `placement.json` / `arm_fit/` → `export-bundles` → `render_fit_gate.py`.

Other commands: `collect`, `train`, `eval`, `rq`, `grid`, `contact-probe`, `sensors`.

Canonical scene + RQ assets: [reports/rss_place_t/README.md](reports/rss_place_t/README.md).

## Dataset (secondary)

```bash
make scene-gen-smoke
# or
uv run scene-gen --config configs/scenes/sphere.yaml --output outputs/scene_gen_smoke
```

## Foundation (polarization)

```bash
make phase0-smoke
# or
uv run phase0
uv run pytest
```

Details and Stokes definitions: [docs/foundation_polarization.md](docs/foundation_polarization.md).

## Portable paths

In-repo paths resolve from the repository root via `sensor_sim.paths` (`repo_path`, `blender_bin`, `visionsim_root`, `rss_root`). External installs use env vars only (`SENSOR_SIM_ISAAC`, optional `SENSOR_SIM_BLENDER`, `SENSOR_SIM_VISIONSIM`, `SENSOR_SIM_PANDA_URDF`). Do not hardcode machine home directories.

## Makefile targets

| Target | Action |
|--------|--------|
| `make sync` | `uv sync` |
| `make test` | `uv run pytest -q --tb=line` |
| `make rss-smoke` | Isaac smoke on kitchen1 |
| `make scene-gen-smoke` | Minimal scene-gen sample |
| `make phase0-smoke` | Low-res polarization smoke |
| `make clean-outputs` | Remove `outputs/` |
