#!/usr/bin/env bash
# The kitchen1 push-T preliminary grid: collect 20 demos, train and eval ACT, Diffusion and SmolVLA on
# 8 conditions x {physical, fast}, then write the report. Uses every visible GPU and fills up to 90 % of
# each card's memory; rerun to resume. Extra arguments go to grid.py (try --dry-run or --help).
#
#   scripts/experiments/kitchen1_grid.sh
#   CUDA_VISIBLE_DEVICES=1 scripts/experiments/kitchen1_grid.sh --gpu-fraction 0.8
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run --locked python scripts/experiments/grid.py \
  --config configs/experiments/push-t-kitchen1-prelim.yaml "$@"
