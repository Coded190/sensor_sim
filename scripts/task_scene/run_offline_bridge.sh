#!/usr/bin/env bash
# Run the offline bridge with separate project and Isaac interpreters.
# The project .venv never imports Isaac Lab.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT_PY="${ROOT}/.venv/bin/python"
ISAAC_PY="${SENSOR_SIM_SO101_PYTHON:?set SENSOR_SIM_SO101_PYTHON to the Isaac/SO-ARM python}"
ISAAC_SITE="${SENSOR_SIM_SO101_SITE:?set SENSOR_SIM_SO101_SITE to that env's site-packages}"
SO101_SRC="${SENSOR_SIM_SO101_SRC:?set SENSOR_SIM_SO101_SRC to the isaac_so_arm101 src tree}"
export PYTHONPATH="${ISAAC_SITE}/isaaclab/source/isaaclab:${ISAAC_SITE}:${SO101_SRC}:${ROOT}/src:${ROOT}/scripts/archive/isaac"

cd "${ROOT}"
env -u PYTHONPATH "${PROJECT_PY}" -m pytest tests/test_asset_library.py tests/test_task_scene_connector.py tests/test_scene_state.py -q

"${ISAAC_PY}" "${ROOT}/scripts/archive/isaac/bridge_render_scene.py"
"${ISAAC_PY}" "${ROOT}/scripts/archive/isaac/bridge_simulate_offline.py"

env -u PYTHONPATH "${PROJECT_PY}" "${ROOT}/scripts/archive/mitsuba/replay_isaac_states.py"
env -u PYTHONPATH "${PROJECT_PY}" "${ROOT}/scripts/task_scene/validate_offline_bridge.py"
