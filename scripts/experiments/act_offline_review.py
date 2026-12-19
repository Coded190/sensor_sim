"""Read archived visible ACT traces and training probes. No model, simulator or renderer."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def goal_screen(images, threshold=35):
    """Green-dominant pixels in display RGB. A proxy for the outline, never a segmentation label."""
    r, g, b = np.moveaxis(images.astype(np.int16), -1, 0)
    green = g - np.maximum(r, b) > threshold
    count = green.sum((-2, -1))
    border = green[..., [0, -1], :].any((-2, -1)) | green[..., :, [0, -1]].any((-2, -1))
    return count, border


def channels(path, stats):
    with np.load(path) as z:
        pol = z["physical_polarization"]
    if pol.shape != (2500, 3, 128, 128) or not np.isfinite(pol).all():
        raise ValueError(path)
    d, q, u = np.moveaxis(pol, 1, 0)
    mean = np.asarray(stats["observation.images.polarization:mean"])
    scale = np.asarray(stats["observation.images.polarization:std"])
    if np.any(scale <= 0):
        raise ValueError("invalid training statistics")
    high = pol.max((0, 2, 3))
    low = pol.min((0, 2, 3))
    return dict(
        peak_abs_standardized=(np.maximum(abs(high - mean), abs(low - mean)) / scale).tolist(),
        std=pol.std((0, 2, 3), dtype=float).tolist(),
        minimum=low.tolist(),
        maximum=high.tolist(),
        nonzero_fraction=float((d > 1e-5).mean()),
        max_identity_error=float(abs(d - np.minimum(1, np.hypot(q, u))).max()),
    )


def analyze(root):
    report = {}
    starts = None
    for view in ("left", "right"):
        stats_path = root / "runs/original" / view / "checkpoints/kitchen1/physical/stokes/act/seed0/final/stats.json"
        report[view] = channels(
            root / "original" / view / "episodes_heldout/kitchen1/observations.npz", json.loads(stats_path.read_text())
        )
        arms = [("original", "s0_rgb"), ("original", "stokes")]
        if view == "left":
            arms += [(arm, "s0_rgb") for arm in ("withdraw52", "withdraw104", "long", "long-ta4", "long-ta2")]
        for arm, mode in arms:
            folder = root / "runs" / arm / view
            sub = Path("kitchen1/physical") / mode / "act"
            probes = []
            stats = Counter()
            by_seed = []
            lost_labels = Counter()
            directions = Counter()
            for seed in range(3):
                key = f"seed{seed}" + ("-demos52" if arm == "withdraw52" else "")
                if "-ta" not in arm:
                    log = folder / "checkpoints" / sub / f"{key}/final/train_log.jsonl"
                    probes.append([r for r in map(json.loads, log.read_text().splitlines()) if r["kind"] == "probe"])
                summary = json.loads((folder / "eval" / sub / f"{key}.json").read_text())
                rows = summary["episodes"]
                poses = [r["start"] for r in rows]
                if starts is None:
                    starts = poses
                if (
                    starts != poses
                    or [r["seed"] for r in rows] != list(range(70000, 70128))
                    or summary["condition"] != mode
                    or summary["study"]["train_seed"] != seed
                ):
                    raise ValueError(folder)
                h = {"long-ta4": 4, "long-ta2": 2}.get(arm, 8)
                if summary["n_action_steps"] != h:
                    raise ValueError("horizon")
                with np.load(folder / "traces" / sub / f"{key}.npz") as z:
                    if not np.array_equal(z["seed"], np.arange(70000, 70128)) or not np.all(z["length"] == 125):
                        raise ValueError("trace drift")
                    coverage = z["coverage"]
                    replans = z["replan"]
                    if not np.array_equal(replans, np.broadcast_to(np.arange(125) % h == 0, coverage.shape)):
                        raise ValueError("replan drift")
                    if mode == "s0_rgb" and arm in ("original", "long-ta4"):
                        steps = z["image_step"]
                        if not (steps == np.arange(0, 125, h)).all():
                            raise ValueError("image alignment")
                        # Sample only through step 40, before the intended overlap.
                        frames = z["image"][:, : 40 // h + 1].copy()
                        early = np.take_along_axis(coverage, steps[:, : frames.shape[1]], axis=1) < 0.05
                        for threshold in (25, 35, 45):
                            counts, border = goal_screen(frames, threshold)
                            stats[f"reset_weak_{threshold}"] += int((counts[:, 0] < 8).sum())
                            stats[f"early_weak_{threshold}"] += int(((counts < 8) & early).any(1).sum())
                            stats[f"early_border_{threshold}"] += int((border & early).any(1).sum())
                        weak = ((goal_screen(frames)[0] < 8) & early).any(1)
                        stats["weak_success"] += sum(int(w and r["success"]) for w, r in zip(weak, rows, strict=True))
                by_seed.append(sum(r["success"] for r in rows))
                for r, cov in zip(rows, coverage, strict=True):
                    hit = np.flatnonzero(cov >= 0.8)
                    stats["n"] += 1
                    stats["reached"] += int(bool(len(hit)) or r["success"])
                    stats["success"] += r["success"]
                    directions[r["start"]["direction"]] += r["success"]
                    if len(hit) and not r["success"]:
                        stats["lost_reached_84"] += int(np.any(cov >= 0.84))
                        stats["lost_replan_at_84"] += int(np.any(cov[::h] >= 0.84))
                        stats["lost_replan_at_80"] += int(np.any(cov[::h] >= 0.80))
                        lost_labels[r["outcome"]] += 1
                        stats["lost_beyond_goal"] += int(r["along_error_m"] > 0)
                        stats["lost_first_hit_before_100"] += int(hit[0] < 100)
            curves = {}
            if probes:
                for samples in zip(*probes, strict=True):
                    step = samples[0]["step"]
                    if any(r["step"] != step for r in samples):
                        raise ValueError("probe alignment")
                    curves[step] = {
                        split: {
                            phase: np.mean(
                                [[r[split][phase]["mae"][k] for k in ("x_mm", "y_mm", "yaw_mrad")] for r in samples],
                                axis=0,
                            ).tolist()
                            for phase in ("all", "approach", "push")
                        }
                        for split in ("train", "heldout")
                    }
            report[f"{arm}-{view}-{mode}"] = dict(
                stats=stats,
                seeds=by_seed,
                success_by_direction=directions,
                lost=lost_labels,
                curves=curves,
                swaps=[p[-1]["heldout"]["sensitivity"] for p in probes],
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root), indent=2, allow_nan=False))
