"""Physical render quality and cost against samples per pixel and film size, on the policy tensors.

    uv run python -m sensor_sim.cli.launch scripts/experiments/render_sweep.py \
        --scene kitchen1 --out SWEEP.json

Drives the scripted expert in Isaac for one jittered episode and freezes the
wrist snapshot at ``--snap-steps`` (approach, contact, mid-push, near goal; the
expert makes contact near step 85 and finishes at 118-132).
For every film size and spp it renders the physical RGB and Stokes cameras
with ``--seeds`` render seeds, reduces them to the 128 x 128 policy tensors
(box average), and compares them with a ``--ref-spp`` render on a 512 film:

- RGB PSNR, peak = the reference tensor's maximum;
- DoLP mean absolute error, DoLP from the box-averaged S0, S1, S2, over pixels
  whose reference S0 exceeds 1e-3;
- the RGB standard deviation across render seeds, mean over pixels;
- the median wall time of one RGB and one Stokes render (replayed graph,
  after one warmup), and ``stack_ms`` = Stokes + 4 x RGB, an estimate of the
  physical stack (RGB, two stereo eyes and the event camera are RGB renders).

The selected setting is the cheapest ``stack_ms`` with PSNR >= --min-psnr and
DoLP MAE <= --max-dolp-mae.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np


def _ints(text: str) -> list[int]:
    return [int(value) for value in text.split(",") if value]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="kitchen1")
    parser.add_argument("--episode-seed", type=int, default=0)
    parser.add_argument("--snap-steps", default="40,85,105,125")
    parser.add_argument("--spps", default="8,16,32,64")
    parser.add_argument("--films", default="128,256,512")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ref-spp", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-psnr", type=float, default=35.0)
    parser.add_argument("--max-dolp-mae", type=float, default=0.02)
    parser.add_argument("--jitter-xy", type=float, default=0.02)
    parser.add_argument("--jitter-yaw", type=float, default=0.17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from sensor_sim.config import load_config
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.envs.factory import make_env, make_task
    from sensor_sim.sensors.measurements import freeze_packet

    config = load_config(
        None, [f"task.start_jitter_xy_m={args.jitter_xy}", f"task.start_jitter_yaw_rad={args.jitter_yaw}"]
    )
    task = make_task(config)
    steps = _ints(args.snap_steps)
    snapshots = {}
    env = make_env(config, args.scene)
    try:
        packet = env.reset(args.episode_seed)
        for step in range(max(steps) + 1):
            if step in steps:
                snapshots[step] = freeze_packet(packet)
            packet = env.step(clip_policy_action(task.expert_action(packet)))
        sweep(args, snapshots, steps)
    finally:
        env.close()


def sweep(args, snapshots: dict, steps: list[int]) -> None:
    from sensor_sim.sensors.measurements import CHANNEL_NAMES, _fit_chw, _fit_map
    from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist
    from sensor_sim.sensors.polarization import stokes_from_film
    from sensor_sim.utils.events import event_line

    def tensors(wrist, snap, spp: int, seed: int) -> dict:
        wrist.spp, wrist.seed = spp, seed
        rgb = wrist(snap, camera="rgb", spp=spp)["rgb"]
        stokes = stokes_from_film(wrist(snap, camera="polarization", spp=spp)["stokes"], CHANNEL_NAMES)
        s0, s1, s2 = (_fit_map(np.asarray(stokes[name]))[0] for name in ("s0", "s1", "s2"))
        dolp = np.zeros_like(s0)
        mask = s0 > 1e-3
        dolp[mask] = np.sqrt(s1[mask] ** 2 + s2[mask] ** 2) / s0[mask]
        return {"rgb": _fit_chw(rgb).astype(np.float64), "dolp": np.clip(dolp, 0.0, 1.0), "s0": s0}

    def timed(wrist, snap, spp: int, camera: str) -> float:
        wrist.spp = spp
        wrist(snap, camera=camera, spp=spp)
        seconds = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            wrist(snap, camera=camera, spp=spp)
            seconds.append(time.perf_counter() - started)
        return 1000.0 * statistics.median(seconds)

    reference_wrist = MitsubaWrist(args.scene, args.ref_spp, film_px=512, seed=10_000)
    try:
        reference = {step: tensors(reference_wrist, snap, args.ref_spp, 10_000) for step, snap in snapshots.items()}
    finally:
        reference_wrist.close()

    rows = []
    first = snapshots[steps[0]]
    for film in _ints(args.films):
        wrist = MitsubaWrist(args.scene, 1, film_px=film, seed=0)
        try:
            for spp in _ints(args.spps):
                rgb_ms = timed(wrist, first, spp, "rgb")
                stokes_ms = timed(wrist, first, spp, "polarization")
                psnr, dolp_mae, seed_std = [], [], []
                for step, snap in snapshots.items():
                    ref = reference[step]
                    peak = float(np.max(ref["rgb"]))
                    stack = []
                    for seed in range(args.seeds):
                        got = tensors(wrist, snap, spp, seed)
                        stack.append(got["rgb"])
                        mse = float(np.mean((got["rgb"] - ref["rgb"]) ** 2))
                        psnr.append(10.0 * np.log10(peak**2 / max(mse, 1e-20)))
                        mask = ref["s0"] > 1e-3
                        dolp_mae.append(float(np.mean(np.abs(got["dolp"][mask] - ref["dolp"][mask]))))
                    seed_std.append(float(np.mean(np.std(np.stack(stack), axis=0))))
                row = {
                    "film_px": film,
                    "spp": spp,
                    "rgb_psnr_db": float(np.mean(psnr)),
                    "rgb_psnr_min_db": float(np.min(psnr)),
                    "dolp_mae": float(np.mean(dolp_mae)),
                    "rgb_seed_std": float(np.mean(seed_std)),
                    "rgb_ms": rgb_ms,
                    "stokes_ms": stokes_ms,
                    "stack_ms": stokes_ms + 4.0 * rgb_ms,
                }
                rows.append(row)
                event_line("render_sweep_row", **row)
        finally:
            wrist.close()

    passing = [row for row in rows if row["rgb_psnr_db"] >= args.min_psnr and row["dolp_mae"] <= args.max_dolp_mae]
    chosen = min(passing, key=lambda row: row["stack_ms"]) if passing else None
    report = {
        "scene": args.scene,
        "snap_steps": steps,
        "ref_spp": args.ref_spp,
        "seeds": args.seeds,
        "rule": f"cheapest stack_ms with rgb_psnr_db >= {args.min_psnr} and dolp_mae <= {args.max_dolp_mae}",
        "chosen": chosen,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    event_line("render_sweep_done", path=str(args.out), chosen=json.dumps(chosen))


if __name__ == "__main__":
    main()
