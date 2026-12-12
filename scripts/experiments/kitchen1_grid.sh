#!/usr/bin/env bash
# The kitchen1 push-T preliminary grid: collect 20 demos, train and eval ACT, Diffusion and SmolVLA on
# 8 conditions x {physical, fast}, then write the report. Uses every visible GPU and fills up to 90 % of
# each card's memory; rerun to resume. Extra arguments go to grid.py (try --dry-run or --help).
#
#   scripts/experiments/kitchen1_grid.sh
#   setsid nohup scripts/experiments/kitchen1_grid.sh > grid.log 2>&1 < /dev/null &    # survives logout
#   CUDA_VISIBLE_DEVICES=1 scripts/experiments/kitchen1_grid.sh --gpu-fraction 0.8
set -euo pipefail
cd "$(dirname "$0")/../.."
# Not `uv run`: a snap-packaged uv moves the run into the user's systemd service, which stops at logout.
[[ -x .venv/bin/python ]] || { echo "no .venv: run uv sync --locked first" >&2; exit 1; }
exec .venv/bin/python scripts/experiments/grid.py \
  --config configs/experiments/push-t-kitchen1-prelim.yaml "$@"
