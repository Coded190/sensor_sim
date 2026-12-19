"""Estimate serial offline collection, fitting and evaluation using aggregate throughputs."""

import argparse
import json
import math

RATES = (1, 2, 2.5, 5, 10, 20, 30, 50, 100)


def estimate(
    *,
    episodes=52,
    duration=6.25,
    hz=20,
    cameras=1,
    render_hz=20,
    examples_s=320,
    updates=12500,
    batch=8,
    eval_episodes=128,
    eval_hz=2.5,
    inference_ms=0,
    step_ms=0,
    overhead_s=0,
    bytes_per_frame=0,
    gpus=1,
    environments=1,
    efficiency=None,
    capture_hz=None,
    latencies_ms=(),
    deadline_ms=50,
):
    """render_hz is single-worker complete camera stacks/s. Use one worker for measured aggregate rates."""
    if efficiency is None:
        if environments != 1:
            raise ValueError("Supply measured parallel efficiency for multiple environments")
        efficiency = 1.0
    if deadline_ms <= 0 or any(t < 0 for t in latencies_ms):
        raise ValueError("Invalid deadline or latency")
    if capture_hz is not None and capture_hz <= 0:
        raise ValueError("Capture rate must be positive")
    if (
        min(episodes, duration, hz, cameras, render_hz, examples_s, batch, eval_hz, gpus, environments, efficiency) <= 0
        or efficiency > 1
    ):
        raise ValueError("Rates and sizes must be positive, efficiency at most one")
    if min(updates, eval_episodes, inference_ms, step_ms, overhead_s, bytes_per_frame) < 0:
        raise ValueError("Costs and counts cannot be negative")
    frames = episodes * math.ceil(duration * hz)
    decisions = eval_episodes * math.ceil(duration * eval_hz)
    throughput = render_hz * environments * efficiency
    render = frames * cameras / throughput
    # An observed end-to-end capture rate already includes stepping and storage.
    collect = frames / capture_hz if capture_hz is not None else render + frames * step_ms / 1000
    fit = updates * batch / examples_s
    evaluation = (
        decisions * (cameras / throughput + inference_ms / 1000)
        + eval_episodes * math.ceil(duration * hz) * step_ms / 1000
    )
    total = collect + fit + evaluation + overhead_s
    return dict(
        observations=frames,
        camera_frames=frames * cameras,
        examples=updates * batch,
        render_s=render,
        collection_s=collect,
        training_s=fit,
        evaluation_s=evaluation,
        inference_s=decisions * inference_ms / 1000,
        wall_s=total,
        gpu_hours=total * gpus / 3600,
        storage_bytes=frames * cameras * bytes_per_frame,
        miss_rate=sum(t > deadline_ms for t in latencies_ms) / len(latencies_ms) if len(latencies_ms) else None,
        collection_rtf=episodes * duration / collect,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=json.loads, help="JSON keyword arguments for estimate")
    args = parser.parse_args()
    rates = [args.settings["render_hz"]] if "render_hz" in args.settings else RATES
    print(json.dumps({rate: estimate(**(args.settings | {"render_hz": rate})) for rate in rates}, indent=2))
