#!/bin/bash
# Trainer interpreter. Isaac Sim's Python loads Kit. Mitsuba, torch, and
# VisionSim come from the sensor_sim environment on PYTHONPATH.
#
#   scripts/policy/with_isaac.sh scripts/policy/run_closed_loop.py smoke --scenes kitchen1
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export SENSOR_SIM_ISAAC_PYTHON=1
export PYTHONPATH="${ROOT}/.vendor/isaaclab:${ROOT}/.venv/lib/python3.12/site-packages:${ROOT}/src:/home/cmoore/visionsim${PYTHONPATH:+:$PYTHONPATH}"
exec /home/cmoore/isaacsim/python.sh "$@"
