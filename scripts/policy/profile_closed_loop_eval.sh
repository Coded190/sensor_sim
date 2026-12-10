#!/usr/bin/env bash
# One-episode cProfile of continuous-stream eval (baseline Gantt companion).
#
#   scripts/policy/profile_closed_loop_eval.sh
#
# Writes:
#   reports/rss_place_t/closed_loop/timing_remeasure/latest/eval.prof
# Open with: snakeviz reports/rss_place_t/closed_loop/timing_remeasure/latest/eval.prof
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/reports/rss_place_t/closed_loop/timing_remeasure/latest"
mkdir -p "$OUT"
PROF="$OUT/eval.prof"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
# Short remasure default: spp=1 / 8 control steps. Override with EVAL_STEPS / SPP.
EVAL_STEPS="${EVAL_STEPS:-8}"
SPP="${SPP:-1}"
POLICY="${POLICY:-act}"
"$ROOT/scripts/policy/with_isaac.sh" -m cProfile -o "$PROF" \
  "$ROOT/scripts/policy/run_closed_loop.py" eval \
  --scenes kitchen1 \
  --backend isaac \
  --version fast \
  --condition all \
  --policy "$POLICY" \
  --seed 0 \
  --episodes 1 \
  --eval-steps "$EVAL_STEPS" \
  --spp "$SPP"
echo "event=cprofile_write path=$PROF spp=$SPP eval_steps=$EVAL_STEPS"
if command -v snakeviz >/dev/null 2>&1; then
  echo "event=snakeviz_hint cmd=snakeviz_$PROF"
else
  "$ROOT/.venv/bin/python" -m pip install snakeviz >/dev/null 2>&1 || true
  echo "event=snakeviz_hint cmd=snakeviz_$PROF"
fi
