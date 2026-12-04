#!/usr/bin/env bash
# Install the VisionSim tree that contains the Cycles transmission and emission passes.
#
# uv sync reads ../visionsim. That directory is not in the sensor_sim git repo,
# and the passes are not on wision-lab/visionsim. This script clones that
# upstream at eda2b4b and applies third_party/visionsim-transmission-emission.patch.
# It does not push anywhere.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${VISIONSIM_ROOT:-"$ROOT/../visionsim"}"
PATCH="$ROOT/third_party/visionsim-transmission-emission.patch"
BASE="eda2b4bb3f578562cefa7e449f6845375d58e41f"
REMOTE="https://github.com/wision-lab/visionsim.git"

if [[ ! -f "$PATCH" ]]; then
  echo "event=visionsim_patch_missing patch=$PATCH" >&2
  exit 1
fi

if [[ ! -d "$DEST/.git" ]]; then
  mkdir -p "$(dirname "$DEST")"
  git clone "$REMOTE" "$DEST"
fi

MARKER="$DEST/visionsim/simulate/config.py"
if [[ ! -f "$MARKER" ]] || ! grep -q "include_transmission_pass" "$MARKER"; then
  git -C "$DEST" fetch --depth 1 origin "$BASE"
  git -C "$DEST" checkout --detach FETCH_HEAD
  git -C "$DEST" apply --check "$PATCH"
  git -C "$DEST" apply "$PATCH"
  echo "event=visionsim_patch_applied dest=$DEST base=$BASE"
else
  echo "event=visionsim_patch_present dest=$DEST"
fi

if ! grep -q "include_transmission_pass" "$MARKER" || ! grep -q "include_emission_pass" "$MARKER"; then
  echo "event=visionsim_passes_missing file=$MARKER" >&2
  exit 1
fi
echo "event=visionsim_passes_ok file=$MARKER"
