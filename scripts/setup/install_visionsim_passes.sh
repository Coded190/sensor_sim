#!/usr/bin/env bash
# Install the VisionSim tree that contains the Cycles transmission and emission passes.
#
# uv sync reads third_party/visionsim. That tree is in this repo and already
# contains the transmission and emission passes. If it is absent, this script
# clones wision-lab/visionsim at eda2b4b and applies
# third_party/visionsim-transmission-emission.patch, visionsim-v2e-quiet-frames.patch and
# visionsim-v2e-hdr-intensity.patch.
# It does not push anywhere and it does not run uv sync.
#
# A full git clone prints little until the pack finishes, and a credential
# prompt waits forever when this script has no terminal. The clone is shallow,
# prompts are disabled, and a heartbeat prints every 30 seconds during fetch.

set -euo pipefail

export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${VISIONSIM_ROOT:-"$ROOT/third_party/visionsim"}"
PATCH="$ROOT/third_party/visionsim-transmission-emission.patch"
EVENTS_PATCH="$ROOT/third_party/visionsim-v2e-quiet-frames.patch"
HDR_PATCH="$ROOT/third_party/visionsim-v2e-hdr-intensity.patch"
BASE="$(cat "$ROOT/third_party/visionsim_COMMIT")"
REMOTE="https://github.com/wision-lab/visionsim.git"
PULSE_PID=""

pulse_start() {
  local message="$1"
  (
    while true; do
      sleep 30
      echo "$message"
    done
  ) &
  PULSE_PID=$!
}

pulse_stop() {
  if [[ -n "${PULSE_PID}" ]]; then
    # The sleep inside the heartbeat is a child. Killing only the shell leaves
    # that sleep running.
    mapfile -t kids < <(ps --ppid "$PULSE_PID" -o pid= 2>/dev/null || true)
    kill "$PULSE_PID" 2>/dev/null || true
    if ((${#kids[@]} > 0)); then
      kill "${kids[@]}" 2>/dev/null || true
    fi
    wait "$PULSE_PID" 2>/dev/null || true
    PULSE_PID=""
  fi
}

trap pulse_stop EXIT

if [[ ! -f "$PATCH" ]]; then
  echo "event=visionsim_patch_missing patch=$PATCH" >&2
  exit 1
fi

if [[ ! -d "$DEST/.git" && ! -f "$DEST/visionsim/simulate/config.py" ]]; then
  mkdir -p "$(dirname "$DEST")"
  echo "event=visionsim_clone_start dest=$DEST"
  pulse_start "event=visionsim_clone_still_running dest=$DEST"
  git clone --progress --depth 1 "$REMOTE" "$DEST"
  pulse_stop
  echo "event=visionsim_clone_done dest=$DEST"
fi

MARKER="$DEST/visionsim/simulate/config.py"
if [[ ! -f "$MARKER" ]] || ! grep -q "include_transmission_pass" "$MARKER"; then
  echo "event=visionsim_fetch_start dest=$DEST base=$BASE"
  pulse_start "event=visionsim_fetch_still_running dest=$DEST"
  git -C "$DEST" fetch --depth 1 origin "$BASE"
  pulse_stop
  git -C "$DEST" checkout --detach FETCH_HEAD
  git -C "$DEST" apply --check "$PATCH" "$EVENTS_PATCH" "$HDR_PATCH"
  git -C "$DEST" apply "$PATCH" "$EVENTS_PATCH" "$HDR_PATCH"
  echo "event=visionsim_patch_applied dest=$DEST base=$BASE"
else
  echo "event=visionsim_patch_present dest=$DEST"
fi

if ! grep -q "include_transmission_pass" "$MARKER" || ! grep -q "include_emission_pass" "$MARKER"; then
  echo "event=visionsim_passes_missing file=$MARKER" >&2
  exit 1
fi
echo "event=visionsim_passes_ok file=$MARKER"
