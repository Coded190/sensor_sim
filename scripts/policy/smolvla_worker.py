"""SmolVLA process. Run with the LeRobot interpreter, not the sensor_sim environment.

    $SENSOR_SIM_LEROBOT_PYTHON scripts/policy/smolvla_worker.py --checkpoint DIR_OR_HUB_ID

The parent (``sensor_sim.policies.smolvla``) writes one ``.npz`` per request
(``cam_<camera>`` 3x128x128 in [0, 1] per camera, ``state``, ``task``) and sends one JSON line:

- ``{"cmd": "infer", "path": ...}``: one chunk, with ``preprocess_s``, ``forward_s``
  (CUDA-synchronized ``predict_action_chunk``) and ``postprocess_s``;
- ``{"cmd": "profile", "path": ..., "out": DIR, "repeats": N}``: torch.profiler over
  N forwards (wait 2, warmup 5, active N-7); writes a Chrome trace, CPU and CUDA
  self-time stacks, and the top-op table;
- ``{"cmd": "close"}``.

Each image feature ``observation.images.<camera>`` reads ``cam_<camera>``; a
feature with no matching array gets the wrist image. The state is zero-padded or
cut to the checkpoint's state size, so ``lerobot/smolvla_base`` (three cameras,
6-D state) also runs, for timing only.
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

_POLICY = None
_PRE = None
_POST = None


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _load(checkpoint: str) -> dict:
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained(checkpoint)
    policy.config.device = device
    policy.to(device)
    policy.eval()
    overrides = {"device_processor": {"device": device}}
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides=overrides,
        postprocessor_overrides=overrides,
    )
    global _POLICY, _PRE, _POST
    _POLICY, _PRE, _POST = policy, preprocessor, postprocessor
    state = policy.config.robot_state_feature
    return {
        "status": "ready",
        "checkpoint": checkpoint,
        "device": str(next(policy.parameters()).device),
        "load_s": time.perf_counter() - started,
        "image_features": [str(key) for key in policy.config.image_features],
        "state_dim": int(state.shape[0]) if state is not None else 0,
        "chunk_size": int(policy.config.chunk_size),
        "num_steps": int(policy.config.num_steps),
        "parameters": int(sum(p.numel() for p in policy.parameters())),
        "torch": torch.__version__,
    }


def _batch(path: str) -> dict:
    blob = np.load(path, allow_pickle=False)
    wrist = torch.from_numpy(np.asarray(blob["cam_wrist"], dtype=np.float32))
    state = np.asarray(blob["state"], dtype=np.float32).reshape(-1)
    feature = _POLICY.config.robot_state_feature
    want = int(feature.shape[0]) if feature is not None else state.size
    fitted = np.zeros(want, dtype=np.float32)
    fitted[: min(want, state.size)] = state[:want]
    batch = {}
    for key in _POLICY.config.image_features:
        name = "cam_" + str(key).removeprefix("observation.images.")
        batch[key] = torch.from_numpy(np.asarray(blob[name], dtype=np.float32)) if name in blob.files else wrist
    batch["observation.state"] = torch.from_numpy(fitted)
    batch["task"] = str(np.asarray(blob["task"]).reshape(-1)[0])
    return batch


def _forward(batch: dict) -> tuple[torch.Tensor, dict]:
    times = {}
    started = time.perf_counter()
    processed = _PRE(dict(batch))
    _sync()
    times["preprocess_s"] = time.perf_counter() - started
    started = time.perf_counter()
    with torch.no_grad():
        chunk = _POLICY.predict_action_chunk(processed)
    _sync()
    times["forward_s"] = time.perf_counter() - started
    started = time.perf_counter()
    actions = _POST(chunk)
    actions = actions.detach().float().cpu()
    times["postprocess_s"] = time.perf_counter() - started
    return actions, times


def _infer(request: dict) -> dict:
    if "noise_seed" in request:
        torch.manual_seed(int(request["noise_seed"]))
    actions, times = _forward(_batch(request["path"]))
    return {"status": "ok", "action_chunk": actions[0].numpy().tolist(), **times}


def _profile(request: dict) -> dict:
    from torch._C._profiler import _ExperimentalConfig
    from torch.profiler import ProfilerActivity, profile, record_function, schedule

    batch = _batch(request["path"])
    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)
    repeats = max(8, int(request.get("repeats", 27)))
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    forward_s = []
    with profile(
        activities=activities,
        schedule=schedule(wait=2, warmup=5, active=repeats - 7, repeat=1),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        # export_stacks writes an empty file without verbose stacks.
        experimental_config=_ExperimentalConfig(verbose=True),
    ) as prof:
        for _ in range(repeats):
            with record_function("smolvla/forward"):
                _actions, times = _forward(batch)
            forward_s.append(times["forward_s"])
            prof.step()
    trace = out / "smolvla_trace.json"
    prof.export_chrome_trace(str(trace))
    written = {"trace": str(trace)}
    for metric in ("self_cuda_time_total", "self_cpu_time_total"):
        if metric == "self_cuda_time_total" and not torch.cuda.is_available():
            continue
        target = out / f"smolvla_{metric.split('_')[1]}.stacks"
        try:
            prof.export_stacks(str(target), metric)
            written[metric] = str(target)
        except Exception as exc:  # export_stacks needs with_stack and a supported build
            written[f"{metric}_error"] = str(exc)[:200]
    sort = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    table = out / "smolvla_top_ops.txt"
    table.write_text(prof.key_averages().table(sort_by=sort, row_limit=25), encoding="utf-8")
    written["table"] = str(table)
    return {"status": "ok", "files": written, "forward_s_list": forward_s, "forward_s": float(np.median(forward_s))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="lerobot/smolvla_base")
    args = parser.parse_args()
    try:
        ready = _load(args.checkpoint)
    except Exception:
        print(json.dumps({"status": "failed", "traceback": traceback.format_exc()}), flush=True)
        return
    print(json.dumps(ready), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        command = request.get("cmd", "infer")
        if command == "close":
            return
        try:
            response = _profile(request) if command == "profile" else _infer(request)
        except Exception:
            response = {"status": "failed", "traceback": traceback.format_exc()}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
