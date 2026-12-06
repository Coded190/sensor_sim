#!/bin/bash
# Trainer interpreter. Isaac Sim's Python loads Kit. Mitsuba, torch, and
# VisionSim come from the sensor_sim environment on PYTHONPATH.
#
#   export SENSOR_SIM_ISAAC=/path/to/isaacsim/python.sh
#   scripts/policy/with_isaac.sh scripts/policy/run_closed_loop.py smoke --scenes kitchen1
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${SENSOR_SIM_ISAAC:-}" ]]; then
  echo "reason=sensor_sim_isaac_unset set SENSOR_SIM_ISAAC to Isaac Sim's python.sh" >&2
  exit 1
fi
ISAAC="${SENSOR_SIM_ISAAC}"
VISIONSIM="${SENSOR_SIM_VISIONSIM:-${ROOT}/third_party/visionsim}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export SENSOR_SIM_ISAAC_PYTHON=1
export PYTHONPATH="${ROOT}/.vendor/isaaclab:${ROOT}/.venv/lib/python3.12/site-packages:${ROOT}/src:${VISIONSIM}${PYTHONPATH:+:$PYTHONPATH}"
exec "${ISAAC}" "$@"
