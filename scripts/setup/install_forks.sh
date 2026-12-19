#!/usr/bin/env bash
# Apply the VisionSim transmission and emission passes and the Mitsuba
# reuse_graph plus CUDA polarized variants, then compile once.
#
# Entry point:
#   bash scripts/setup/install_forks.sh
#
# Call chain:
#   install_forks.sh
#     -> scripts/setup/install_visionsim_passes.sh
#          uses third_party/visionsim, or clones eda2b4b and applies
#          third_party/visionsim-transmission-emission.patch and
#          third_party/visionsim-v2e-quiet-frames.patch and
#          third_party/visionsim-v2e-hdr-intensity.patch
#     -> scripts/setup/install_mitsuba_fork.sh
#          uses third_party/mitsuba3, or clones v3.9.1 and applies
#          third_party/mitsuba-reuse-graph.patch and
#          third_party/mitsuba-variants.patch, fetches submodules, runs uv sync
#
# Success lines: event=visionsim_passes_ok and event=mitsuba_fork_ok.
# This script does not push to wision-lab/visionsim or mitsuba-renderer/mitsuba3.

set -euo pipefail

export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
echo "event=install_forks_start root=$ROOT"
bash "$ROOT/scripts/setup/install_visionsim_passes.sh"
bash "$ROOT/scripts/setup/install_mitsuba_fork.sh"
echo "event=install_forks_ok"
