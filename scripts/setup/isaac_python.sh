#!/usr/bin/env bash
# Drop-in for SENSOR_SIM_ISAAC: on-disk Isaac Lab/Sim Python (no download).
#
#   export SENSOR_SIM_ISAAC=$PWD/scripts/setup/isaac_python.sh
#   scripts/policy/with_isaac.sh scripts/policy/run_closed_loop.py smoke --scenes kitchen1
#
# Default tree: ../moore/isaac_so_arm101/.venv next to this repo. Override with
# SENSOR_SIM_ISAAC_VENV. Repairs are limited to retargeting a broken python
# symlink; this script never installs Isaac.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_VENV="$(cd "$ROOT/.." && pwd)/moore/isaac_so_arm101/.venv"
VENV="${SENSOR_SIM_ISAAC_VENV:-$DEFAULT_VENV}"
PYTHON="$VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "reason=isaac_python_missing path=$PYTHON set SENSOR_SIM_ISAAC_VENV" >&2
  exit 1
fi
# Pip Isaac Sim lives under site-packages/isaacsim (not next to a binary python.sh).
export SENSOR_SIM_PANDA_URDF="${SENSOR_SIM_PANDA_URDF:-$VENV/lib/python3.11/site-packages/isaacsim/exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description/robots/panda_arm_hand.urdf}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
exec "$PYTHON" "$@"
