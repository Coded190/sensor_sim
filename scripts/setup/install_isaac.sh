#!/usr/bin/env bash
# Create the Isaac Sim 5.1 environment (Python 3.11) that smoke, collect and eval run under, install
# VisionSIM into it, and build the patched Mitsuba for it. About 20 GB of downloads. Safe to rerun.
#
#   scripts/setup/install_isaac.sh                                # venv at <repo>/.venv-isaac
#   SENSOR_SIM_ISAAC_VENV=/path/to/venv scripts/setup/install_isaac.sh
#
# The default needs no configuration. For another path, put SENSOR_SIM_ISAAC_VENV in .env (.env.example).
# Versions are pinned by isaac-constraints.txt, frozen from the working lab venv (2026-12-12).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/setup/env.sh"
VENV="${SENSOR_SIM_ISAAC_VENV:-$ROOT/.venv-isaac}"
PYTHON="$VENV/bin/python"
CONSTRAINTS="$ROOT/scripts/setup/isaac-constraints.txt"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
# A Python that uv downloaded names clang as its compiler; packages built from source would use it.
export CC="${CC:-gcc}" CXX="${CXX:-g++}"

[[ -x "$PYTHON" ]] || uv venv --python 3.11 "$VENV"
# Install the lab venv's exact package list without resolving it: Isaac's metadata pins other versions of
# some packages (typing-extensions, websockets) than the venv that worked, so no resolver accepts the list.
# It has torch 2.7 for CUDA 12.8, which Isaac Lab 2.3 expects and which also covers Blackwell (sm_120).
uv pip install --python "$PYTHON" --no-deps -r "$CONSTRAINTS" -e "$ROOT/third_party/visionsim" \
  --build-constraints "$ROOT/scripts/setup/isaac-build-constraints.txt" --index-strategy unsafe-best-match \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128

SENSOR_SIM_ISAAC_VENV="$VENV" bash "$ROOT/scripts/setup/build_mitsuba_py311.sh"
SENSOR_SIM_ISAAC_VENV="$VENV" "$ROOT/scripts/with_isaac.sh" -c \
  "import isaacsim, isaaclab, mitsuba, visionsim, sensor_sim.envs.rollouts; print('event=isaac_env_ok')"
[[ "$VENV" == "$ROOT/.venv-isaac" ]] || echo "Put this line in $ROOT/.env:  SENSOR_SIM_ISAAC_VENV=$VENV"
