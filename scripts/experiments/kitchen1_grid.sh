#!/usr/bin/env bash
# The kitchen1 push-T experiment, start to finish: collect 50 demos and 6 held-out demos, train and eval
# ACT, Diffusion and SmolVLA on 8 conditions x {physical, fast}, report, then run the follow-up studies
# that need one training seed (grid.py, --studies). Uses every visible GPU and fills up to 90 % of each card's memory; rerun the same
# command to resume. Arguments are added to the ones below, and a repeated one replaces them.
#
#   scripts/experiments/kitchen1_grid.sh --dry-run                                     # list the jobs
#   setsid nohup scripts/experiments/kitchen1_grid.sh > grid.log 2>&1 < /dev/null &    # survives logout
#   scripts/experiments/kitchen1_grid.sh --studies ""                                  # the main grid only
#   scripts/experiments/kitchen1_grid.sh --skip-main --studies seeds                   # later: training seeds 1 and 2
#   scripts/experiments/kitchen1_grid.sh --skip-main --studies challenges              # a second machine's share
#   CUDA_VISIBLE_DEVICES=1 scripts/experiments/kitchen1_grid.sh --gpu-fraction 0.8
#
# SigLIP is frozen so that SmolVLA is the same experiment on a 16 GB and on a 96 GB card;
# --no-freeze-vision trains it too, which needs more than 16 GB.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Not `uv run`: a snap-packaged uv moves the run into the user's systemd service, which stops at logout.
[[ -x .venv/bin/python ]] || { echo "no .venv: run uv sync --locked first" >&2; exit 1; }
exec .venv/bin/python scripts/experiments/grid.py \
  --config configs/experiments/push-t-kitchen1-prelim.yaml --freeze-vision \
  --studies cross,camouflage,drop,samples,challenges "$@"
