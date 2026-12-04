#!/usr/bin/env bash
# Install the Mitsuba 3.9.1 tree that contains reuse_graph and the CUDA
# polarized variants.
#
# uv sync reads ../src/mitsuba3. That directory is not in the sensor_sim git
# repo. This script clones tag v3.9.1, applies
# third_party/mitsuba-reuse-graph.patch and third_party/mitsuba-variants.patch,
# then runs uv sync, which compiles the tree into .venv.
#
# The variant list is not part of the reuse_graph source diff. It is a CMake
# setting. Upstream's default list omits cuda_ad_spectral_polarized. The
# variants patch writes that list into pyproject.toml so uv passes it to CMake.
#
# Hang guards:
# - GIT_TERMINAL_PROMPT=0 and ssh BatchMode fail instead of waiting for a
#   username or passphrase. A successful empty GIT_ASKPASS is not set, because
#   git would retry that forever.
# - Submodules are fetched with --depth 1. A full recursive fetch of embree,
#   OpenEXR, and mitsuba-data prints nothing for a long time and looks stuck.
# - A 30 second heartbeat is printed while git or uv is quiet.
# - An interrupted clone leaves .git behind. The script still fetches
#   submodules when the DrJit cmake-defaults directory is missing.
# - uv sync -v streams the compiler log. Without -v, uv hides it until the
#   Mitsuba build finishes.
#
# Layout after a successful run:
#   <parent>/sensor_sim
#   <parent>/src/mitsuba3
#   <parent>/visionsim          (required before uv sync; install_forks.sh clones it)

set -euo pipefail

export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${MITSUBA_SRC:-"$ROOT/../src/mitsuba3"}"
PATCH="$ROOT/third_party/mitsuba-reuse-graph.patch"
VARIANT_PATCH="$ROOT/third_party/mitsuba-variants.patch"
TAG="v3.9.1"
REMOTE="https://github.com/mitsuba-renderer/mitsuba3.git"
REQUIRED_VARIANT="cuda_ad_spectral_polarized"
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

if [[ ! -f "$PATCH" || ! -f "$VARIANT_PATCH" ]]; then
  echo "event=mitsuba_fork_missing reuse=$PATCH variants=$VARIANT_PATCH" >&2
  exit 1
fi

if [[ ! -d "$ROOT/../visionsim/visionsim" ]]; then
  echo "event=visionsim_missing detail=run_install_forks_sh_first path=$ROOT/../visionsim" >&2
  exit 1
fi

if [[ ! -d "$DEST/.git" ]]; then
  mkdir -p "$(dirname "$DEST")"
  echo "event=mitsuba_clone_start dest=$DEST tag=$TAG"
  git clone --progress --branch "$TAG" --depth 1 "$REMOTE" "$DEST"
  echo "event=mitsuba_clone_done dest=$DEST"
fi

HEADER="$DEST/include/mitsuba/render/integrator.h"
if [[ ! -f "$HEADER" ]] || ! grep -q "m_reuse_graph" "$HEADER"; then
  git -C "$DEST" apply --check "$PATCH"
  git -C "$DEST" apply "$PATCH"
  echo "event=mitsuba_patch_applied dest=$DEST"
else
  echo "event=mitsuba_patch_present dest=$DEST"
fi

if ! grep -q "$REQUIRED_VARIANT" "$DEST/pyproject.toml"; then
  git -C "$DEST" apply --check "$VARIANT_PATCH"
  git -C "$DEST" apply "$VARIANT_PATCH"
  echo "event=mitsuba_variants_patch_applied dest=$DEST"
else
  echo "event=mitsuba_variants_patch_present dest=$DEST"
fi

if ! grep -q "m_reuse_graph" "$HEADER" || ! grep -q "$REQUIRED_VARIANT" "$DEST/pyproject.toml"; then
  echo "event=mitsuba_tree_incomplete dest=$DEST" >&2
  exit 1
fi

NEED="$DEST/ext/drjit/ext/drjit-core/ext/nanothread/ext/cmake-defaults"
IOR="$DEST/resources/data/ior"
if [[ ! -d "$NEED" || ! -d "$IOR" ]]; then
  echo "event=mitsuba_submodules_start dest=$DEST detail=depth_1_recursive_fetch"
  pulse_start "event=mitsuba_submodules_still_running dest=$DEST"
  git -C "$DEST" submodule update --init --recursive --depth 1 --jobs 4
  pulse_stop
  echo "event=mitsuba_submodules_done dest=$DEST"
fi

if [[ ! -d "$NEED" || ! -d "$IOR" ]]; then
  echo "event=mitsuba_submodules_missing cmake_defaults=$NEED ior=$IOR" >&2
  exit 1
fi

# The generated mitsuba.conf names every variant in a dictionary. Only the
# "enabled" list is what CMake compiles. Match that list, not the dictionary.
stale=0
if [[ -d "$DEST/build" ]]; then
  while IFS= read -r conf; do
    enabled="$(awk '/"enabled"[[:space:]]*:/,/]/' "$conf")"
    if ! grep -q "\"${REQUIRED_VARIANT}\"" <<<"$enabled"; then
      echo "event=mitsuba_stale_config path=$conf"
      rm -f "$conf" "$(dirname "$conf")/CMakeCache.txt"
      stale=1
    fi
  done < <(find "$DEST/build" -name mitsuba.conf -type f)
fi

cd "$ROOT"
echo "event=mitsuba_compile_start detail=uv_sync_compiles_mitsuba expected_quiet_gaps_during_one_compiler_invocation stale=$stale"
pulse_start "event=mitsuba_compile_still_running dest=$DEST"
if [[ "$stale" == 1 ]]; then
  uv sync -v --reinstall-package mitsuba
else
  uv sync -v
fi
pulse_stop
echo "event=mitsuba_compile_done"

uv run python - <<PY
import mitsuba as mi
from pathlib import Path

required = "${REQUIRED_VARIANT}"
compiled = list(mi.variants())
print("event=mitsuba_variants list=" + ",".join(compiled))
print(f"event=mitsuba_import file={mi.__file__}")
if required not in compiled:
    raise SystemExit(f"event=mitsuba_variant_missing required={required}")

candidates = []
src = Path(mi.__file__).resolve()
for parent in src.parents:
    candidate = parent / "include" / "mitsuba" / "render" / "integrator.h"
    if candidate.is_file():
        candidates.append(candidate)
        break
text = ""
for candidate in candidates:
    text = candidate.read_text()
    print(f"event=mitsuba_header path={candidate}")
    break
if "m_reuse_graph" not in text:
    raise SystemExit("event=mitsuba_wrong_tree detail=reuse_graph_missing")
print("event=mitsuba_fork_ok")
PY
