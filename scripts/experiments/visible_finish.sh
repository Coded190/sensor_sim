#!/usr/bin/env bash
# Join a separately resumed withdrawal capture and concurrent fits to the main study.
set -euo pipefail
root=$(realpath "$1")
export PYTHONPATH="$PWD:$PWD/scripts/experiments" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec >>"$root/finish.log" 2>&1
date
for unit in visible-t-followup visible-t-fits visible-t-withdraw-capture; do
    while systemctl --user is-active --quiet "$unit.service"; do sleep 30; done
done
test -s "$root/withdraw/left/audit.json"
exec 9>"$root/continuation.lock"
flock -n 9
stages=()
for stage in primary stopping fixed withdraw; do
    date
    .venv/bin/python scripts/experiments/act_followup.py "$root" "$stage" --execute
    stages+=("$stage")
    .venv/bin/python scripts/experiments/act_followup_report.py "$root" "${stages[@]}"
done
date
