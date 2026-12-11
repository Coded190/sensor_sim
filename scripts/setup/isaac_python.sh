#!/usr/bin/env bash
# Use a pip-installed Isaac Sim venv as SENSOR_SIM_ISAAC.
#
#   export SENSOR_SIM_ISAAC_VENV=/path/to/isaacsim-venv    # Python 3.11 with isaacsim installed
#   uv run sensor-sim smoke --scenes kitchen1               # picks this shim up automatically
#
# This script never installs Isaac Sim; see docs/setup.md.
set -euo pipefail
if [[ -z "${SENSOR_SIM_ISAAC_VENV:-}" ]]; then
  echo "reason=isaac_venv_unset set SENSOR_SIM_ISAAC_VENV to a pip-installed Isaac Sim venv (docs/setup.md)" >&2
  exit 1
fi
PYTHON="$SENSOR_SIM_ISAAC_VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "reason=isaac_python_missing path=$PYTHON" >&2
  exit 1
fi
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
exec "$PYTHON" "$@"
