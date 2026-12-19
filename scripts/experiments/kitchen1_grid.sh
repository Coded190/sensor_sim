#!/usr/bin/env bash
# The kitchen1 push-T experiment: collect 50 demos and 6 held-out demos, train and eval ACT, Diffusion and
# SmolVLA on approximate and physical sensors, run the studies, report. Uses every visible GPU; rerun the same
# command to resume. What each share holds: SHARES in grid.py and docs/experiments/kitchen1-push-t-preliminary.md.
#
#   scripts/experiments/kitchen1_grid.sh --share 1 --dry-run       # list the jobs of the first machine
#   scripts/experiments/kitchen1_grid.sh --share 1 --stages collect                     # only its demos
#   setsid nohup scripts/experiments/kitchen1_grid.sh --share 1 > grid.log 2>&1 < /dev/null &   # survives logout
#   scripts/experiments/kitchen1_grid.sh --share 2 --same-as <share 1 run>/grid/fingerprint.json   # second machine
#   scripts/experiments/kitchen1_grid.sh                           # both shares on one machine
#   scripts/experiments/kitchen1_grid.sh --policies act --studies ""                    # any other selection
#
# SigLIP is frozen so that SmolVLA is the same experiment on a 16 GB and on a 96 GB card;
# --no-freeze-vision trains it too, which needs more than 16 GB.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Not `uv run`: a snap-packaged uv moves the run into the user's systemd service, which stops at logout.
[[ -x .venv/bin/python ]] || { echo "no .venv: run uv sync --locked first" >&2; exit 1; }
share=(--share all)
for arg in "$@"; do
  case "$arg" in --share* | --studies* | --policies* | --conditions* | --skip-main) share=() ;; esac
done
exec .venv/bin/python scripts/experiments/grid.py \
  --config configs/experiments/push-t-kitchen1-prelim.yaml --freeze-vision "${share[@]}" "$@"
