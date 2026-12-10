"""Assemble budgets.json from eval JSON + optional SmolVLA timed call.

    PYTHONPATH=src python scripts/policy/remeasure_budgets.py \
      --act reports/.../act/seed0.json \
      --diffusion reports/.../diffusion/seed0.json \
      --smolvla-seconds 0.12

Definition:
  free_sensor_s = chunk_budget_s(policy) - policy_call_s
where policy_call_s is the median measured sample_chunk / predict_action_chunk.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys_path_note = str(ROOT / "src")

import sys

sys.path.insert(0, sys_path_note)

from sensor_sim.policy.closed_loop import (  # noqa: E402
    chunk_budget_s,
    free_sensor_s,
    policy_budget_s,
)


OUT = ROOT / "reports/rss_place_t/closed_loop/timing_remeasure"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _from_eval(path: Path, kind: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") or []
    policy_calls: list[float] = []
    sensor_rows: list[dict] = []
    for episode in episodes:
        policy_calls.extend(float(v) for v in episode.get("policy_seconds") or [])
        for replan in episode.get("replans") or []:
            sensor_rows.append(replan.get("sensor_seconds") or {})
    call_s = _median(policy_calls)
    chunk = chunk_budget_s(kind)
    return {
        "kind": kind,
        "checkpoint_eval": str(path),
        "chunk_budget_s": chunk,
        "policy_budget_s": policy_budget_s(),
        "policy_call_s_median": call_s,
        "policy_call_n": len(policy_calls),
        "free_sensor_s": None if call_s is None else free_sensor_s(kind, call_s),
        "definition": "free_sensor_s = chunk_budget_s - policy_call_s (measured)",
        "sensor_seconds_last_replan": sensor_rows[-1] if sensor_rows else {},
    }


def time_smolvla(n_warm: int = 1, n_meas: int = 3) -> dict:
    """Real SmolVLA timed call via the lerobot worker environment."""
    import os
    import subprocess
    import tempfile

    python = os.environ.get("SENSOR_SIM_LEROBOT_PYTHON", "").strip()
    if not python:
        python = str(Path.home() / "moore/lerobot/.venv/bin/python")
    worker = ROOT / "scripts/policy/smolvla_worker.py"
    if not Path(python).is_file() or not worker.is_file():
        return {"status": "skipped", "reason": "lerobot_or_worker_missing", "python": python}

    with tempfile.TemporaryDirectory(prefix="smolvla_time_") as tmp:
        folder = Path(tmp)
        # Minimal batch: room/wrist RGB + state + task.
        room = np.zeros((224, 224, 3), dtype=np.float32)
        wrist = np.zeros((224, 224, 3), dtype=np.float32)
        state = np.zeros((8,), dtype=np.float32)
        np.savez(folder / "req.npz", room=room, wrist=wrist, state=state, task=np.array(["Place the T on the mark."]))
        err_path = folder / "worker.stderr"
        proc = subprocess.Popen(
            [python, str(worker), "--dir", str(folder)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_path.open("w", encoding="utf-8"),
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def _next_json() -> dict:
            while True:
                line = proc.stdout.readline()
                if not line:
                    err_text = err_path.read_text(encoding="utf-8", errors="replace")[:4000]
                    raise RuntimeError(f"smolvla_worker_eof stderr={err_text!r}")
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                return json.loads(line)

        try:
            ready = _next_json()
        except Exception as exc:
            proc.kill()
            return {"status": "failed", "reason": str(exc)}
        if ready.get("status") != "ready":
            proc.kill()
            return {"status": "failed", "ready": ready}
        times = []
        for i in range(n_warm + n_meas):
            req = folder / f"frame_{i}.npz"
            np.savez(req, room=room, wrist=wrist, state=state, task=np.array(["Place the T on the mark."]))
            started = time.perf_counter()
            proc.stdin.write(json.dumps({"path": str(req)}) + "\n")
            proc.stdin.flush()
            try:
                response = _next_json()
            except Exception as exc:
                proc.kill()
                return {"status": "failed", "reason": str(exc)}
            elapsed = time.perf_counter() - started
            if response.get("status") != "ok":
                proc.kill()
                return {"status": "failed", "response": response}
            if i >= n_warm:
                times.append(elapsed)
        proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
        call_s = _median(times)
        chunk = 50.0 / 30.0
        return {
            "status": "ok",
            "kind": "smolvla",
            "chunk_budget_s": chunk,
            "policy_budget_s": None,
            "policy_call_s_median": call_s,
            "policy_call_n": len(times),
            "free_sensor_s": None if call_s is None else float(chunk) - float(call_s),
            "definition": "free_sensor_s = (50/30) - policy_call_s for SmolVLA classification window",
            "ready": ready,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--smolvla-seconds", type=float, default=None, help="Skip live call; record this median.")
    parser.add_argument("--out", type=Path, default=OUT / "latest" / "budgets.json")
    args = parser.parse_args()
    report = {
        "machine": platform.node(),
        "python": platform.python_version(),
        "created_unix": time.time(),
        "act": _from_eval(args.act, "act"),
        "diffusion": _from_eval(args.diffusion, "diffusion"),
    }
    if args.smolvla_seconds is not None:
        chunk = 50.0 / 30.0
        report["smolvla"] = {
            "status": "injected",
            "kind": "smolvla",
            "chunk_budget_s": chunk,
            "policy_call_s_median": float(args.smolvla_seconds),
            "free_sensor_s": chunk - float(args.smolvla_seconds),
            "definition": "free_sensor_s = (50/30) - policy_call_s",
        }
    else:
        report["smolvla"] = time_smolvla()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=budgets_write path={args.out}", flush=True)


if __name__ == "__main__":
    main()
