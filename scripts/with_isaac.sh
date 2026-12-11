#!/usr/bin/env bash
# Run a Python script or module under Isaac Sim's interpreter with sensor_sim importable.
#
#   scripts/with_isaac.sh my_script.py --arg
#   scripts/with_isaac.sh -m sensor_sim smoke --scenes kitchen1
#   scripts/with_isaac.sh --print-env
#
# The environment is built by sensor_sim.cli.launch (the same code the sensor-sim
# command uses when it re-executes itself under Isaac). Configure Isaac with
# SENSOR_SIM_ISAAC or SENSOR_SIM_ISAAC_VENV; see docs/setup.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/.venv/bin/python" -m sensor_sim.cli.launch "$@"
