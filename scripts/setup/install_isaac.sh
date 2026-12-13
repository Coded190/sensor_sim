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

[[ -x "$PYTHON" ]] || uv venv --python 3.11 "$VENV"
# Isaac Lab 2.3 expects torch 2.7 built for CUDA 12.8 (which also covers Blackwell, sm_120).
uv pip install --python "$PYTHON" -c "$CONSTRAINTS" \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.0' 'torchvision==0.22.0'
uv pip install --python "$PYTHON" -c "$CONSTRAINTS" --index-strategy unsafe-best-match \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 \
  'isaacsim[all]==5.1.0' 'isaaclab==2.3.0' 'mitsuba==3.9.1' 'drjit==1.5.0' pyyaml
uv pip install --python "$PYTHON" -c "$CONSTRAINTS" -e "$ROOT/third_party/visionsim"

SENSOR_SIM_ISAAC_VENV="$VENV" bash "$ROOT/scripts/setup/build_mitsuba_py311.sh"
SENSOR_SIM_ISAAC_VENV="$VENV" "$ROOT/scripts/with_isaac.sh" -c \
  "import isaacsim, isaaclab, mitsuba, visionsim, sensor_sim.envs.rollouts; print('event=isaac_env_ok')"
[[ "$VENV" == "$ROOT/.venv-isaac" ]] || echo "Put this line in $ROOT/.env:  SENSOR_SIM_ISAAC_VENV=$VENV"
