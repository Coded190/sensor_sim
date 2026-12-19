#!/usr/bin/env bash
# Continue the visible-T study after the independent primary, expert and fixed capture jobs.
set -euo pipefail
root=$(realpath "$1")
experiments="$PWD/scripts/experiments"
export PYTHONPATH="$PWD:$experiments" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python="$PWD/.venv/bin/python"
exec 9>"$root/continuation.lock"
flock -n 9
exec >>"$root/continuation.log" 2>&1

wait_for_unit() {
    while systemctl --user is-active --quiet "visible-t-$1.service"; do sleep 30; done
}

capture_withdrawal() {
    wait_for_unit expert
    test -s "$root/expert.json"
    if ! "$python" -c 'import json,sys; c=json.load(open(sys.argv[1]))["counts"]; sys.exit(c["withdraw"] < max(116,c["original"]))' "$root/expert.json"; then
        echo 'Withdrawal expert did not meet the gate'
        return
    fi
    test -s "$root/bank/bank.json"
    wait_for_unit fixed-capture
    for action in withdraw left; do
        "$python" "$experiments/visible_t.py" "$root/withdraw" "$root/bank" "$action" >>"$root/withdraw-capture.log" 2>&1
    done
}

stages=()
run_stage() {
    date
    "$python" "$experiments/act_followup.py" "$root" "$1" --execute
    stages+=("$1")
    "$python" "$experiments/act_followup_report.py" "$root" "${stages[@]}"
}

date
capture_withdrawal &
capture=$!
wait_for_unit primary
# Recheck all completion stamps and weight hashes before using the primary outputs.
run_stage primary
run_stage stopping
wait_for_unit fixed-capture
run_stage fixed
wait "$capture"
if test -s "$root/bank/bank.json"; then run_stage withdraw; fi
date
