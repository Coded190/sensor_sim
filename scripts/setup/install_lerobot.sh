#!/usr/bin/env bash
# Create the LeRobot environment that trains and runs SmolVLA, and download its weights.
# Safe to rerun.
#
#   scripts/setup/install_lerobot.sh                                  # venv at <repo>/.venv-lerobot
#   SENSOR_SIM_LEROBOT_VENV=/path/to/venv scripts/setup/install_lerobot.sh
#
# sensor_sim finds <repo>/.venv-lerobot by itself; for another path, export
# SENSOR_SIM_LEROBOT_PYTHON=<venv>/bin/python. Packages are pinned by lerobot-requirements.txt,
# frozen from the working lab venv; LeRobot itself is pinned to the commit used there (0.5.2).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${SENSOR_SIM_LEROBOT_VENV:-$ROOT/.venv-lerobot}"
PYTHON="$VENV/bin/python"
LEROBOT_COMMIT=9bc2df80bb2be79553e88946a3bfd1795f97726f

[[ -x "$PYTHON" ]] || uv venv --python 3.12 "$VENV"
uv pip install --python "$PYTHON" -r "$ROOT/scripts/setup/lerobot-requirements.txt"
uv pip install --python "$PYTHON" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot@$LEROBOT_COMMIT"
# SmolVLA's checkpoint and its VLM backbone. Set HF_HOME first to keep them off a small home disk.
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download

for repo in ("lerobot/smolvla_base", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"):
    print("event=hf_download", repo, snapshot_download(repo), flush=True)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401

print("event=lerobot_env_ok", flush=True)
PY
