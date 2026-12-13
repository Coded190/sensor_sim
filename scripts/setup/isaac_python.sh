#!/usr/bin/env bash
# Use a pip-installed Isaac Sim venv as SENSOR_SIM_ISAAC.
#
# The venv is SENSOR_SIM_ISAAC_VENV (shell or .env), else <repo>/.venv-isaac. sensor-sim picks this shim up itself.
#
# This script never installs Isaac Sim; see docs/setup.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/setup/env.sh"
PYTHON="${SENSOR_SIM_ISAAC_VENV:-$ROOT/.venv-isaac}/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "reason=isaac_python_missing path=$PYTHON run scripts/setup/install_isaac.sh or set SENSOR_SIM_ISAAC_VENV (docs/setup.md)" >&2
  exit 1
fi
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
exec "$PYTHON" "$@"
