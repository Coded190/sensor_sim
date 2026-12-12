"""What the arm and the T did at every eval step, and a failure label from it.

``<run>/traces/<scene>/<version>/<condition>/<policy>/seed<k>.npz`` holds
arrays with leading axes (episode, step):

- ``state`` (8), ``pinch_m`` (3), ``hand_yaw_rad``, ``t_m`` (3), ``t_yaw_rad``,
  ``contact_n`` (peak hand force during the step), ``coverage``;
- ``action`` (5), the policy's raw command in metres, radians and gripper, and
  ``replan``, true where a new chunk starts;
- ``goal_m`` (3), ``goal_yaw_rad``, ``seed`` and ``length`` (steps run) per episode;
- ``image``: the RGB image the policy saw, every ``IMAGE_EVERY`` steps
  (``image_step``, ``image_count``), as uint8 H×W×3 scaled per episode with gamma 2.2, for viewing only.

``failure`` names how an episode ended. The labels are rules on the trace with
the thresholds below, so check them against the images before relying on them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sensor_sim.tasks.place_t.geometry import footprint_overlap, wrapped_angle

IMAGE_EVERY = 5
CONTACT_N = 1.0e-4
MOVED_M = 0.005  # less than this and the T was not pushed
NEAR_COVERAGE = 0.70  # below the 0.80 threshold, but close
SHORT_SHARE = 0.5  # moved less than this share of the way: contact was lost
YAW_LIMIT_DEG = 12.0  # about the yaw error that alone fails the coverage threshold
OUTCOMES = (
    "success",
    "near_miss",
    "never_touched",
    "touched_not_pushed",
    "lost_contact",
    "rotated",
    "off_line",
    "short",
    "overshoot",
)


class EvalTrace:
    def __init__(self) -> None:
        self.episodes: list[dict[str, np.ndarray]] = []
        self._rows: list[dict] = []
        self._images: list[np.ndarray] = []
        self._image_steps: list[int] = []

    def step(self, step: int, before: dict, action: np.ndarray, after: dict, image=None, replan: bool = False) -> None:
        """One control step: the state the policy saw, its raw command, and the force during the step."""
        from sensor_sim.tasks.place_t.expert import pinch_world

        hand = np.asarray(before["hand_pose"], dtype=np.float64)
        self._rows.append(
            {
                "state": np.asarray(before.get("state", np.zeros(8)), dtype=np.float32),
                "pinch_m": np.asarray(pinch_world(hand), dtype=np.float64),
                "hand_yaw_rad": float(np.arctan2(hand[1, 0], hand[0, 0])),
                "t_m": np.asarray(before["t_position"], dtype=np.float64),
                "t_yaw_rad": float(before["t_yaw"]),
                "action": np.asarray(action, dtype=np.float32).reshape(-1)[:5],
                "replan": bool(replan),
                "contact_n": max(
                    float(after.get("step_tee_force_n", 0.0)), float(after.get("step_finger_force_n", 0.0))
                ),
            }
        )
        if image is not None and step % IMAGE_EVERY == 0:
            self._images.append(np.asarray(image, dtype=np.float32))
            self._image_steps.append(step)

    def finish(self, pose: dict, seed: int) -> dict:
        """Close the episode; return the numbers that go into its eval record."""
        rows, self._rows = self._rows, []
        if not rows:
            raise ValueError("no step was recorded in this episode")
        images, self._images = self._images, []
        steps, self._image_steps = self._image_steps, []
        episode: dict[str, Any] = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        goal, goal_yaw = np.asarray(pose["goal"], dtype=np.float64), float(pose["goal_yaw"])
        rects = pose.get("rects")
        episode["coverage"] = np.array(
            [
                footprint_overlap(t, yaw, goal, goal_yaw, rects)["coverage"]
                for t, yaw in zip(episode["t_m"], episode["t_yaw_rad"], strict=True)
            ]
        )
        episode.update(goal_m=goal, goal_yaw_rad=np.float64(goal_yaw), seed=np.int64(seed))
        episode["image_step"] = np.asarray(steps, dtype=np.int64)
        episode["image"] = view_images(images)
        self.episodes.append(episode)
        return describe(episode, np.asarray(pose["position"], dtype=np.float64), float(pose["yaw"]), rects)

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stacked: dict[str, Any] = {
            key: stack_padded([episode[key] for episode in self.episodes]) for key in self.episodes[0]
        }
        stacked["length"] = np.array([len(episode["t_yaw_rad"]) for episode in self.episodes])
        stacked["image_count"] = np.array([len(episode["image_step"]) for episode in self.episodes])
        np.savez_compressed(path, **stacked)
        return path


def stack_padded(arrays: list[np.ndarray]) -> np.ndarray:
    """Stack episodes; one that stopped early is filled with zeros past its ``length``."""
    shape = tuple(max(sizes) for sizes in zip(*(array.shape for array in arrays), strict=True))
    out = np.zeros((len(arrays), *shape), dtype=arrays[0].dtype)
    for index, array in enumerate(arrays):
        out[(index, *(slice(size) for size in array.shape))] = array
    return out


def view_images(images: list[np.ndarray]) -> np.ndarray:
    """3×H×W linear images to uint8 H×W×3, scaled by the episode's 99.5th percentile."""
    if not images:
        return np.zeros((0, 0, 0, 3), dtype=np.uint8)
    stack = np.stack(images)
    stack = np.clip(stack / max(float(np.percentile(stack, 99.5)), 1e-6), 0.0, 1.0) ** (1 / 2.2)
    return (stack * 255).round().astype(np.uint8).transpose(0, 2, 3, 1)


def describe(episode: dict[str, np.ndarray], final: np.ndarray, final_yaw: float, rects=None) -> dict:
    """Signed end error along and across the start-to-goal line, contact counts, and the outcome label."""
    start, goal, goal_yaw = episode["t_m"][0], episode["goal_m"], float(episode["goal_yaw_rad"])
    line = goal[:2] - start[:2]
    distance = float(np.linalg.norm(line))
    along = line / distance if distance > 1e-9 else np.array([1.0, 0.0])
    across = np.array([-along[1], along[0]])
    error = final[:2] - goal[:2]
    touching = episode["contact_n"] > CONTACT_N
    steps = np.flatnonzero(touching)
    coverage = footprint_overlap(final, final_yaw, goal, goal_yaw, rects)["coverage"]
    trace = {
        "along_error_m": float(error @ along),  # negative: short of the goal
        "across_error_m": float(error @ across),
        "signed_yaw_error_deg": float(np.degrees(wrapped_angle(final_yaw - goal_yaw))),
        "t_moved_m": float(np.linalg.norm(final[:2] - start[:2])),
        "start_distance_m": distance,
        "first_contact_step": int(steps[0]) if len(steps) else None,
        "last_contact_step": int(steps[-1]) if len(steps) else None,
        "contact_steps": int(touching.sum()),
        "peak_coverage": float(max(coverage, float(episode["coverage"].max()))),
        "yaw_command_saturated": float(np.mean(np.abs(episode["action"][:, 3]) >= 0.05)),
        "idle_end_steps": idle_steps(episode["pinch_m"]),
    }
    trace["outcome"] = outcome(coverage, trace)
    return trace


def idle_steps(pinch: np.ndarray, limit_m: float = 0.001) -> int:
    """Steps at the end of the episode in which the hand moved less than ``limit_m``."""
    moving = np.flatnonzero(np.linalg.norm(np.diff(pinch, axis=0), axis=1) >= limit_m)
    return int(len(pinch) - 1 - (moving[-1] + 1 if len(moving) else 0))


def outcome(coverage: float, trace: dict) -> str:
    from sensor_sim.tasks.place_t.task import COVERAGE_THRESHOLD

    if coverage >= COVERAGE_THRESHOLD:
        return "success"
    if coverage >= NEAR_COVERAGE:
        return "near_miss"
    if trace["t_moved_m"] < MOVED_M:
        return "touched_not_pushed" if trace["contact_steps"] else "never_touched"
    if trace["t_moved_m"] < SHORT_SHARE * trace["start_distance_m"]:
        return "lost_contact"
    if abs(trace["signed_yaw_error_deg"]) > YAW_LIMIT_DEG:
        return "rotated"
    if abs(trace["across_error_m"]) > abs(trace["along_error_m"]):
        return "off_line"
    return "short" if trace["along_error_m"] < 0 else "overshoot"
