#!/bin/bash
# Trainer interpreter. Isaac Sim's Python loads Kit. Mitsuba, torch, and
# VisionSim come from the sensor_sim environment on PYTHONPATH.
#
#   # default: scripts/setup/isaac_python.sh (on-disk Isaac, no download)
#   scripts/policy/with_isaac.sh scripts/policy/run_closed_loop.py smoke --scenes kitchen1
#
#   export SENSOR_SIM_ISAAC=/path/to/isaacsim/python.sh   # optional override
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_ISAAC="$ROOT/scripts/setup/isaac_python.sh"
ISAAC="${SENSOR_SIM_ISAAC:-$DEFAULT_ISAAC}"
if [[ ! -e "$ISAAC" ]]; then
  echo "reason=sensor_sim_isaac_missing path=$ISAAC" >&2
  exit 1
fi
export SENSOR_SIM_ISAAC="$ISAAC"
VISIONSIM="${SENSOR_SIM_VISIONSIM:-${ROOT}/third_party/visionsim}"
ISAAC_SITE="$("$ISAAC" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
ISAAC_VERSION="$("$ISAAC" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export SENSOR_SIM_ISAAC_PYTHON=1
# On-disk Isaac is Python 3.11; the editable Mitsuba build is 3.12. Allow the
# matching PyPI wheel in that env so Kit can run without a second Isaac download.
if [[ "$ISAAC_VERSION" == "3.11" ]]; then
  export SENSOR_SIM_ALLOW_WHEEL_MITSUBA="${SENSOR_SIM_ALLOW_WHEEL_MITSUBA:-1}"
fi
# Isaac's site-packages first (isaaclab, and any Mitsuba/mujoco built for that
# interpreter). Only append the project 3.12 site-packages when Isaac itself is
# 3.12 — mixing 3.12 binary wheels into 3.11 Kit breaks mujoco/mitsuba imports.
SENSOR_SITE=""
if [[ "$ISAAC_VERSION" == "3.12" ]]; then
  SENSOR_SITE="${ROOT}/.venv/lib/python3.12/site-packages:"
fi
export PYTHONPATH="${ISAAC_SITE:+$ISAAC_SITE:}${ROOT}/.vendor/isaaclab:${SENSOR_SITE}${ROOT}/src:${VISIONSIM}${PYTHONPATH:+:$PYTHONPATH}"
exec "${ISAAC}" "$@"
