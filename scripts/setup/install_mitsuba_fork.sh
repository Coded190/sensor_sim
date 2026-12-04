#!/usr/bin/env bash
# Install the Mitsuba 3.9.1 tree that contains reuse_graph.
#
# uv sync reads ../src/mitsuba3. That directory is not in the sensor_sim git
# repo. This script clones the v3.9.1 tag, applies third_party/mitsuba-reuse-graph.patch,
# and then runs uv sync, which compiles the tree into .venv.
#
# Layout after a successful run:
#   <parent>/sensor_sim
#   <parent>/src/mitsuba3
#   <parent>/visionsim          (still required; this script does not clone it)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${MITSUBA_SRC:-"$ROOT/../src/mitsuba3"}"
PATCH="$ROOT/third_party/mitsuba-reuse-graph.patch"
TAG="v3.9.1"

if [[ ! -f "$PATCH" ]]; then
  echo "event=mitsuba_fork_missing patch=$PATCH" >&2
  exit 1
fi

if [[ ! -d "$DEST/.git" ]]; then
  mkdir -p "$(dirname "$DEST")"
  git clone --branch "$TAG" --depth 1 https://github.com/mitsuba-renderer/mitsuba3.git "$DEST"
  git -C "$DEST" submodule update --init --recursive
fi

if ! grep -q "m_reuse_graph" "$DEST/include/mitsuba/render/integrator.h"; then
  git -C "$DEST" apply --check "$PATCH"
  git -C "$DEST" apply "$PATCH"
  echo "event=mitsuba_patch_applied dest=$DEST"
else
  echo "event=mitsuba_patch_present dest=$DEST"
fi

cd "$ROOT"
uv sync

uv run python - <<'PY'
import mitsuba as mi
from pathlib import Path
print(f"event=mitsuba_import file={mi.__file__}")
header = Path(mi.__file__).resolve().parents[1] / "include" / "mitsuba" / "render" / "integrator.h"
# Editable installs point at the source tree. The wheel layout has no include/.
candidates = [header]
src = Path(mi.__file__).resolve()
for parent in src.parents:
    candidate = parent / "include" / "mitsuba" / "render" / "integrator.h"
    if candidate.is_file():
        candidates.append(candidate)
        break
text = ""
for candidate in candidates:
    if candidate.is_file():
        text = candidate.read_text()
        print(f"event=mitsuba_header path={candidate}")
        break
if "m_reuse_graph" not in text:
    raise SystemExit("event=mitsuba_wrong_tree detail=reuse_graph_missing")
print("event=mitsuba_fork_ok")
PY
