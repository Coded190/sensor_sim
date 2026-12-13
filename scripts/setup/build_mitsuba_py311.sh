#!/usr/bin/env bash
# Build the patched Mitsuba fork (graph reuse, CUDA polarized variants) for Isaac
# Sim's Python 3.11 and install it into a cache folder that the Isaac launcher
# puts ahead of Isaac's own site-packages. Isaac's venv is not modified.
#
#   scripts/setup/build_mitsuba_py311.sh        # Isaac's venv: SENSOR_SIM_ISAAC_VENV, else <repo>/.venv-isaac
#
# Output: $SENSOR_SIM_MITSUBA_PY311 (default ~/.cache/sensor_sim/mitsuba-reuse-graph-cp311).
# Success line: event=mitsuba_py311_ok.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/setup/env.sh"
SRC="${SENSOR_SIM_MITSUBA_SRC:-$ROOT/third_party/mitsuba3}"
CACHE="${SENSOR_SIM_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sensor_sim}"
TARGET="${SENSOR_SIM_MITSUBA_PY311:-$CACHE/mitsuba-reuse-graph-cp311}"
PYTHON="${SENSOR_SIM_ISAAC_VENV:-$ROOT/.venv-isaac}/bin/python"
WHEELS="$CACHE/wheels"

if ! grep -q "m_reuse_graph" "$SRC/include/mitsuba/render/integrator.h"; then
  echo "reason=mitsuba_fork_unpatched run scripts/setup/install_forks.sh first" >&2
  exit 1
fi
mkdir -p "$WHEELS"
# A Python that uv downloaded names clang as its compiler, and scikit-build-core would use it.
export CC="${CC:-gcc}" CXX="${CXX:-g++}"
# Reuses $SRC/build/cp311-cp311-linux_x86_64, so a rebuild is incremental.
uv build --wheel --python "$PYTHON" -o "$WHEELS" "$SRC"
WHEEL="$(ls -t "$WHEELS"/mitsuba-*-cp311-*.whl | head -1)"
rm -rf "$TARGET"
# Mitsuba links drjit's libraries by relative path, so drjit goes into the same folder.
uv pip install --python "$PYTHON" --no-deps --target "$TARGET" "$WHEEL" "drjit==1.5.0"
"$PYTHON" - "$TARGET" <<'EOF'
import sys

sys.path.insert(0, sys.argv[1])
import mitsuba as mi

mi.set_variant("cuda_ad_spectral_polarized")
assert sys.argv[1] in mi.__file__, mi.__file__
print(f"event=mitsuba_py311_ok path={mi.__file__}")
EOF
