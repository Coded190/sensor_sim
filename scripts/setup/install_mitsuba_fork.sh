#!/usr/bin/env bash
# Install the Mitsuba 3.9.1 tree that contains reuse_graph and the CUDA
# polarized variants.
#
# uv sync reads third_party/mitsuba3, which is the patched tree in this repo.
# If that tree is absent, this script clones tag v3.9.1 and applies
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
# - CUDA_VISIBLE_DEVICES is cleared for the compile. nanobind stubgen imports
#   Mitsuba, and a visible GPU makes that process spin in the CUDA shutdown.
# - A CMake cache whose ninja binary is gone is deleted. uv would otherwise
#   reuse it and fail the rebuild.
# - The import check requires direct_url.json to point at this source tree and
#   requires reuse_graph in libmitsuba.so. A PyPI wheel has neither.
#
# Layout after a successful run:
#   sensor_sim/third_party/mitsuba3
#   sensor_sim/third_party/visionsim   (required before uv sync)

set -euo pipefail

export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${MITSUBA_SRC:-"$ROOT/third_party/mitsuba3"}"
PATCH="$ROOT/third_party/mitsuba-reuse-graph.patch"
VARIANT_PATCH="$ROOT/third_party/mitsuba-variants.patch"
OPENEXR_PATCH="$ROOT/third_party/mitsuba-openexr-cstdint.patch"
BASE="$(cat "$ROOT/third_party/mitsuba3_COMMIT")"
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

if [[ ! -d "$ROOT/third_party/visionsim/visionsim" && ! -d "$ROOT/../visionsim/visionsim" ]]; then
  echo "event=visionsim_missing detail=run_install_forks_sh_first path=$ROOT/third_party/visionsim" >&2
  exit 1
fi

if [[ ! -d "$DEST/.git" && ! -f "$DEST/include/mitsuba/render/integrator.h" ]]; then
  mkdir -p "$(dirname "$DEST")"
  echo "event=mitsuba_clone_start dest=$DEST commit=$BASE"
  git init "$DEST"
  git -C "$DEST" fetch --progress --depth 1 "$REMOTE" "$BASE"
  git -C "$DEST" checkout --detach FETCH_HEAD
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

# OpenEXR 2.x uses uint64_t without <cstdint>; GCC 13+ rejects that. The file
# lives in a submodule, so apply with patch(1) after the submodules exist.
TILED="$DEST/ext/openexr/OpenEXR/IlmImf/ImfTiledMisc.cpp"
if ! grep -q "#include <cstdint>" "$TILED"; then
  patch -d "$DEST" -p1 --forward --silent < "$OPENEXR_PATCH"
  echo "event=mitsuba_openexr_patch_applied dest=$DEST"
else
  echo "event=mitsuba_openexr_patch_present dest=$DEST"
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

# The cp312 build directory is the one this machine compiles. A missing
# polarized library means the venv is still on a wheel or an older config.
BUILD_DIR="$DEST/build/cp312-cp312-linux_x86_64"
shopt -s nullglob
polarized_libs=("$BUILD_DIR"/python/mitsuba/cuda_ad_spectral_polarized*.so)
shopt -u nullglob
if [[ ${#polarized_libs[@]} -eq 0 ]]; then
  cache="$BUILD_DIR/CMakeCache.txt"
  if [[ -f "$cache" ]]; then
    ninja_path="$(sed -n 's/^CMAKE_MAKE_PROGRAM[^=]*=//p' "$cache" | head -1)"
    if [[ -n "$ninja_path" && ! -x "$ninja_path" ]]; then
      rm -f "$cache"
      echo "event=mitsuba_cmake_cache_reset reason=ninja_missing"
    fi
  fi
  echo "event=mitsuba_reinstall reason=polarized_library_missing"
  stale=1
fi

cd "$ROOT"
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo "event=mitsuba_fork_missing reason=uv_missing" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES=""
export MITSUBA_SRC="$DEST"
echo "event=mitsuba_compile_start detail=uv_sync_compiles_mitsuba expected_quiet_gaps_during_one_compiler_invocation stale=$stale"
pulse_start "event=mitsuba_compile_still_running dest=$DEST"
if [[ "$stale" == 1 ]]; then
  uv sync --locked -v --reinstall-package mitsuba
else
  uv sync --locked -v
fi
pulse_stop
echo "event=mitsuba_compile_done"

uv run --no-sync python - <<PY
import json
import os
from pathlib import Path

import mitsuba as mi

required = "${REQUIRED_VARIANT}"
compiled = list(mi.variants())
print("event=mitsuba_variants list=" + ",".join(compiled))
loaded = Path(mi.__file__).resolve()
print(f"event=mitsuba_import file={loaded}")
if required not in compiled:
    raise SystemExit(
        "event=mitsuba_variant_missing required="
        + required
        + " available="
        + ",".join(sorted(compiled))
    )

dest = Path(os.environ["MITSUBA_SRC"]).resolve()
header = dest / "include" / "mitsuba" / "render" / "integrator.h"
if not header.is_file() or "m_reuse_graph" not in header.read_text(encoding="utf-8"):
    raise SystemExit("event=mitsuba_wrong_tree detail=reuse_graph_missing")
print(f"event=mitsuba_header path={header}")
from importlib.metadata import distribution

record = json.loads(distribution("mitsuba").read_text("direct_url.json") or "{}")
source = record.get("url", "")
print(
    "event=mitsuba_direct_url url="
    + source
    + " editable="
    + str(int(bool(record.get("dir_info", {}).get("editable"))))
)
if source != dest.as_uri():
    raise SystemExit("event=mitsuba_wrong_tree detail=not_local_src")
library = loaded.parent / "libmitsuba.so"
blob = library.read_bytes()
if b"reuse_graph" not in blob or b"graph_replay" not in blob:
    raise SystemExit("event=mitsuba_wrong_tree detail=binary_missing_reuse_graph")
print("event=mitsuba_fork_ok")
PY
