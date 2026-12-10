"""CUDA SmolVLA process. Run with the lerobot environment, not sensor_sim/.venv.

    $SENSOR_SIM_LEROBOT_PYTHON scripts/policy/smolvla_worker.py --dir RUN

The parent writes one ``.npz`` per request. This process loads
``lerobot/smolvla_base`` once, runs ``predict_action_chunk`` (not
``select_action``), and returns index 0. Polarization arrays in the file are
counted and then dropped before the preprocessor.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    del args
    try:
        ready = _load()
    except Exception:
        print(json.dumps({"status": "failed", "traceback": traceback.format_exc()}), flush=True)
        return
    print(json.dumps(ready), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("cmd") == "close":
            return
        try:
            response = _infer(request["path"])
        except Exception:
            response = {"status": "failed", "traceback": traceback.format_exc()}
        print(json.dumps(response), flush=True)


def _load() -> dict:
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.to(device)
    policy.eval()
    # Saved processors hardcode cuda; override so CPU-only hosts still load.
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path="lerobot/smolvla_base",
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": device}},
    )
    for step in getattr(preprocessor, "steps", []):
        if hasattr(step, "device"):
            step.device = device
    for step in getattr(postprocessor, "steps", []):
        if hasattr(step, "device"):
            step.device = device
    global _POLICY, _PRE, _POST
    _POLICY = policy
    _PRE = preprocessor
    _POST = postprocessor
    device = str(next(policy.parameters()).device)
    return {
        "status": "ready",
        "policy_device": device,
        "policy_load_seconds": time.perf_counter() - started,
        "image_features": [str(key) for key in policy.config.image_features],
        "chunk_size": int(policy.config.chunk_size),
    }


def _infer(path: str) -> dict:
    blob = np.load(path, allow_pickle=False)
    polarization = [key for key in blob.files if key.startswith("polarization_")]
    image_keys = [str(key) for key in _POLICY.config.image_features]
    if len(image_keys) < 2:
        raise RuntimeError(f"image_features={image_keys}")
    room = torch.from_numpy(np.asarray(blob["room"], dtype=np.float32)).permute(2, 0, 1)
    wrist = torch.from_numpy(np.asarray(blob["wrist"], dtype=np.float32)).permute(2, 0, 1)
    state = torch.from_numpy(np.asarray(blob["state"], dtype=np.float32).reshape(-1))
    task = str(np.asarray(blob["task"]).reshape(-1)[0])
    batch = {
        image_keys[0]: room,
        image_keys[1]: wrist,
        "observation.state": state,
        "task": task,
    }
    leaked = [key for key in polarization if key in batch]
    processed = _PRE(batch)
    with torch.no_grad():
        chunk = _POLICY.predict_action_chunk(processed)
    normalized = chunk.detach().float().cpu().reshape(-1, chunk.shape[-1])[0].numpy()
    posted = _POST(chunk)
    posted_array = posted.detach().float().cpu().numpy()
    unnormalized = posted_array.reshape(-1, posted_array.shape[-1])[0]
    return {
        "status": "ok",
        "policy_device": str(next(_POLICY.parameters()).device),
        "action_chunk": chunk[0].detach().float().cpu().numpy().tolist(),
        "action_normalized0": normalized.tolist(),
        "action_unnormalized0": unnormalized.tolist(),
        "chunk_shape": list(chunk.shape[1:]),
        "batch_keys": sorted(batch),
        "polarization_keys": polarization,
        "polarization_in_batch": bool(leaked),
        "task": task,
    }


_POLICY = None
_PRE = None
_POST = None


if __name__ == "__main__":
    main()
