"""Checks on the collected demos: coverage of start poses, motion quality, action ranges and each sensor's images.

Written once to ``<run>/report/dataset.json``. Episodes with unusual motion are
listed for review, not removed: every kept episode already passed the task's
success check.
"""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

import numpy as np

from sensor_sim.envs.timing import CONTROL_HZ
from sensor_sim.sensors.base import POLICY_SENSORS
from sensor_sim.stacks import read_run_json

AXES = ("x_m", "y_m", "z_m", "yaw_rad", "gripper")
CONTACT_N = 1.0e-4


def _range(values: np.ndarray) -> dict:
    return {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
    }


def episode_summary(rows: list[dict]) -> dict:
    hand = np.array([row["hand_xyz"] for row in rows], dtype=np.float64)
    label = np.array([row.get("label", row["action"]) for row in rows], dtype=np.float64)
    action = np.array([row["action"] for row in rows], dtype=np.float64)
    force = np.array([float(row.get("hand_contact_n", 0.0)) for row in rows])
    touching = np.flatnonzero(force > CONTACT_N)
    step = np.linalg.norm(np.diff(hand, axis=0), axis=1)
    jerk = np.diff(hand, n=3, axis=0) * CONTROL_HZ**3 if len(hand) > 3 else np.zeros((1, 3))
    t_start, t_end = np.array(rows[0]["t_position"]), np.array(rows[-1]["next_t_position"])
    return {
        "seed": rows[0].get("seed"),
        "steps": len(rows),
        "t_start_m": t_start.tolist(),
        "t_start_yaw_rad": float(rows[0]["t_yaw"]),
        "hand_start_m": hand[0].tolist(),
        "t_moved_m": float(np.linalg.norm((t_end - t_start)[:2])),
        "path_m": float(step.sum()),
        "idle_share": float(np.mean(step < 1e-3)),
        "rms_jerk_m_s3": float(np.sqrt(np.mean(np.sum(jerk**2, axis=1)))),
        "first_contact_step": int(touching[0]) if len(touching) else None,
        "contact_steps": int(len(touching)),
        "shoved_steps": int(np.sum(np.abs(label - action).max(axis=1) > 1e-6)),
        "peak_force_n": float(force.max()),
    }


def unusual(episodes: list[dict], keys=("path_m", "rms_jerk_m_s3", "first_contact_step", "peak_force_n")) -> list[dict]:
    """Episodes more than 4 robust standard deviations from the median on a motion measure."""
    found = []
    for key in keys:
        values = np.array([np.nan if item[key] is None else item[key] for item in episodes], dtype=np.float64)
        middle = np.nanmedian(values)
        spread = 1.4826 * np.nanmedian(np.abs(values - middle))
        if not np.isfinite(spread) or spread <= 0:
            continue
        for index in np.flatnonzero(~(np.abs(values - middle) <= 4 * spread)):
            found.append(
                {"episode": int(index), "measure": key, "value": episodes[index][key], "median": float(middle)}
            )
    return found


def image_summary(array: np.ndarray) -> dict:
    """Per channel range, spread across frames, and frames that are broken or identical to the one before."""
    frames = array.reshape(len(array), array.shape[1], -1).astype(np.float32) if array.ndim > 2 else array[:, :, None]
    finite = np.isfinite(frames)
    per_frame = np.where(finite, frames, 0.0).mean(axis=2)
    flat = frames.reshape(len(frames), -1)
    constant = flat.max(axis=1) - flat.min(axis=1) < 1e-8
    same = np.array([np.array_equal(a, b) for a, b in zip(flat[1:], flat[:-1], strict=True)])
    return {
        "shape": list(array.shape),
        "channel_min": frames.min(axis=(0, 2)).tolist(),
        "channel_max": frames.max(axis=(0, 2)).tolist(),
        "channel_mean": per_frame.mean(axis=0).tolist(),
        "channel_std": [float(frames[:, c].std(dtype=np.float64)) for c in range(frames.shape[1])],
        "non_finite_values": int((~finite).sum()),
        "constant_frames": int(constant.sum()),
        "repeated_frames": int(same.sum()),
    }


def version_gap(approximate: np.ndarray, physical: np.ndarray) -> dict:
    """RMSE between the approximate and physical policy inputs.

    ``standardized_rmse`` first gives each channel of each version mean 0 and
    spread 1, which is what the policies read, so a difference in overall
    brightness does not count. 0 is identical, 1.41 is unrelated.
    """
    axes = (0, *range(2, approximate.ndim))
    raw, scaled = [], []
    moments = []
    for array in (approximate, physical):
        mean = array.mean(axis=axes, dtype=np.float64, keepdims=True)
        std = array.std(axis=axes, dtype=np.float64, keepdims=True)
        moments.append((mean[0], np.where(std[0] > 1e-6, std[0], 1.0)))
    for a, b in zip(approximate, physical, strict=True):
        raw.append(np.mean((a.astype(np.float64) - b) ** 2))
        scaled.append(np.mean(((a - moments[0][0]) / moments[0][1] - (b - moments[1][0]) / moments[1][1]) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(raw))),
        "approximate_std": float(approximate.std(dtype=np.float64)),
        "physical_std": float(physical.std(dtype=np.float64)),
        "standardized_rmse": float(np.sqrt(np.mean(scaled))),
    }


def dataset_summary(folder: Path) -> dict:
    """Summary of one ``episodes/<scene>`` folder. Reads every image once, one sensor at a time."""
    rows = read_run_json(Path(folder) / "transitions.json")
    episodes = [episode_summary(list(group)) for _, group in groupby(rows, key=lambda row: row.get("episode", 0))]
    label = np.array([row.get("label", row["action"]) for row in rows], dtype=np.float64)
    start = np.array([item["t_start_m"] for item in episodes])
    summary = {
        "episodes": len(episodes),
        "rows": len(rows),
        "start_pose": {
            "t_x_m": _range(start[:, 0]),
            "t_y_m": _range(start[:, 1]),
            "t_yaw_rad": _range(np.unwrap([item["t_start_yaw_rad"] for item in episodes])),
        },
        "label": {axis: _range(label[:, index]) for index, axis in enumerate(AXES)},
        "label_yaw_at_limit_share": float(np.mean(np.abs(label[:, 3]) >= 0.05 - 1e-6)),
        "motion": {
            key: _range(np.array([item[key] for item in episodes if item[key] is not None] or [np.nan]))
            for key in ("path_m", "idle_share", "rms_jerk_m_s3", "first_contact_step", "peak_force_n", "t_moved_m")
        },
        "shoved_steps": int(sum(item["shoved_steps"] for item in episodes)),
        "review": unusual(episodes),
        "per_episode": episodes,
        "inputs": {},
        "approximate_vs_physical": {},
    }
    with np.load(Path(folder) / "observations.npz") as stored:
        for name in ("rgb", *POLICY_SENSORS, "stereo_right", "imu"):
            pair = {}
            for version in ("approximate", "physical"):
                key = f"{version}_{name}"
                if key in stored.files:
                    pair[version] = stored[key]
                    summary["inputs"][key] = image_summary(pair[version])
            if len(pair) == 2:
                summary["approximate_vs_physical"][name] = version_gap(pair["approximate"], pair["physical"])
    return summary
