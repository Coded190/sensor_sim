"""Offline checks of a policy during training, on training demos and on held-out demos.

Run every ``train.probe_every`` steps. They show problems that a loss curve hides:

- **action error** against the expert's label, in mm and mrad, split into the
  approach and the push (first hand contact onward). ``bias`` is the signed mean:
  a small constant yaw error adds up over a push.
- **input sensitivity**: how far the predicted action moves when one input comes
  from the same time step of another demo. Near 0 means the policy ignores that
  input. ACT's first kitchen1 cells ignored the camera and their loss looked normal.
- **stem variation**: spread of each image stem's features across inputs, relative
  to their size. Near 0 means the stem returns the same features for every image.

Offline error does not rank policies by task success, so use it to find faults, not to pick a model.
"""

from __future__ import annotations

import numpy as np
import torch

from sensor_sim.policies.base import ACTION, OBS_IMU, OBS_STATE
from sensor_sim.policies.encoders.data import ACTION_IS_PAD, FRAME_INDEX, stored_name
from sensor_sim.policies.encoders.modules import SensorStems
from sensor_sim.training.log import isolated_rng

AXES = ("x_mm", "y_mm", "z_mm", "yaw_mrad")
PROBE_SAMPLES = 256
PROBE_BATCH = 32
CONTACT_N = 1.0e-4


def frame_table(rows: list[dict]) -> dict[str, np.ndarray]:
    """Per stored frame: episode index, time step, and whether the hand has touched the T yet."""
    episodes, steps, touched = [], [], []
    index, previous, step, contact = -1, object(), 0, False
    for row in rows:
        if row.get("episode", 0) != previous:
            previous, index, step, contact = row.get("episode", 0), index + 1, 0, False
        contact = contact or float(row.get("hand_contact_n", 0.0)) > CONTACT_N
        episodes.append(index)
        steps.append(step)
        touched.append(contact)
        step += 1
    return {"episode": np.array(episodes), "step": np.array(steps), "touched": np.array(touched)}


def partner_samples(current: np.ndarray, table: dict[str, np.ndarray]) -> np.ndarray:
    """For each sample, the sample at the same time step (or the last one) of the next episode."""
    episode, step = table["episode"][current], table["step"][current]
    count = int(episode.max()) + 1
    by_episode = [np.flatnonzero(episode == index) for index in range(count)]
    partners = np.empty(len(current), dtype=np.int64)
    for index in range(count):
        other = by_episode[(index + 1) % count]
        mine = by_episode[index]
        partners[mine] = other[np.searchsorted(step[other], step[mine]).clip(max=len(other) - 1)]
    return partners


def error_summary(error: np.ndarray, valid: np.ndarray) -> dict:
    """Mean absolute and signed error per axis over the valid (sample, action) pairs; metres and radians in."""
    picked = error[valid]
    if not len(picked):
        return {}
    scaled = picked[:, :4] * 1e3
    return {
        "mae": dict(zip(AXES, np.abs(scaled).mean(axis=0).round(4).tolist(), strict=True)),
        "bias": dict(zip(AXES, scaled.mean(axis=0).round(4).tolist(), strict=True)),
        "n": int(len(picked)),
    }


class Probe:
    """Fixed samples of one dataset (``gather``-style tensors plus the rows they came from)."""

    def __init__(self, name: str, data: dict[str, torch.Tensor], rows: list[dict], count: int = PROBE_SAMPLES) -> None:
        self.name = name
        self.data = data
        current = data[FRAME_INDEX][:, -1].cpu().numpy()
        table = frame_table(rows)
        self.partners = partner_samples(current, table)
        self.several = int(table["episode"].max()) > 0
        self.picked = np.unique(np.linspace(0, len(current) - 1, min(count, len(current))).round().astype(np.int64))
        self.touched = table["touched"][current][self.picked]

    def _predict(self, policy, swap: tuple[str, ...] = ()) -> np.ndarray:
        # Diffusion keeps its own noise stream; restarting it gives every pass the same noise.
        had_noise = getattr(policy, "_noise", None)
        if hasattr(policy, "_noise"):
            policy._noise = None
        device = next(policy.parameters()).device
        chunks = []
        for start in range(0, len(self.picked), PROBE_BATCH):
            draw = self.picked[start : start + PROBE_BATCH]
            batch = policy.gather(self.data, torch.as_tensor(draw))
            if swap:
                other = policy.gather(self.data, torch.as_tensor(self.partners[draw]))
                batch.update({key: other[key] for key in swap})
            batch = {key: value.to(device) for key, value in batch.items()}
            chunks.append(policy.predict_action_chunk(batch).float().cpu().numpy())
        if hasattr(policy, "_noise"):
            policy._noise = had_noise
        return np.concatenate(chunks)

    def measure(self, policy, *, sensitivity: bool) -> dict:
        picked = torch.as_tensor(self.picked)
        where = self.data[ACTION].device
        spread: dict[str, list[torch.Tensor]] = {}

        def keep_maps(_module, _inputs, maps) -> None:
            for name, value in maps.items():
                spread.setdefault(name, []).append(value.detach().float())

        hooks = [m.register_forward_hook(keep_maps) for m in policy.modules() if isinstance(m, SensorStems)]
        try:
            predicted = self._predict(policy)
        finally:
            for hook in hooks:
                hook.remove()
        first = int(getattr(policy, "n_obs_steps", 1)) - 1
        span = slice(first, first + predicted.shape[1])
        target = self.data[ACTION][picked.to(where)][:, span].float().cpu().numpy()
        valid = ~self.data[ACTION_IS_PAD][picked.to(where)][:, span].bool().cpu().numpy()
        error = predicted - target
        touched = self.touched[:, None] & valid
        report = {
            "all": error_summary(error, valid),
            "approach": error_summary(error, valid & ~self.touched[:, None]),
            "push": error_summary(error, touched),
            "stem_variation": {name: variation(torch.cat(maps)) for name, maps in spread.items()},
        }
        if sensitivity and self.several:
            report["sensitivity"] = {
                name: change_summary(self._predict(policy, keys) - predicted, valid)
                for name, keys in input_keys(policy).items()
            }
        return report


def input_keys(policy) -> dict[str, tuple[str, ...]]:
    """Batch keys per input: each image sensor (both eyes for stereo), the IMU and the joint state."""
    groups: dict[str, tuple[str, ...]] = {}
    for key in policy.frame_keys:
        name = "imu" if key == OBS_IMU else stored_name(key).removesuffix("_right")
        groups[name] = (*groups.get(name, ()), key)
    groups["state"] = (OBS_STATE,)
    return groups


def change_summary(change: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    picked = np.abs(change[valid]) * 1e3
    return {"xy_mm": round(float(picked[:, :2].mean()), 4), "yaw_mrad": round(float(picked[:, 3].mean()), 4)}


def variation(maps: torch.Tensor) -> float:
    """Standard deviation of the features across inputs over their root mean square."""
    flat = maps.flatten(1)
    return round(float(flat.var(dim=0, unbiased=False).mean().sqrt() / flat.pow(2).mean().sqrt().clamp_min(1e-12)), 5)


def run_probes(policy, probes: list[Probe]) -> dict:
    """Every probe's report. Leaves the weights, the mode and the random state unchanged."""
    training = policy.training
    policy.eval()
    try:
        with isolated_rng(), torch.no_grad():
            # Sensitivity on the held-out demos when there are any: it costs one more pass per input.
            return {probe.name: probe.measure(policy, sensitivity=probe is probes[-1]) for probe in probes}
    finally:
        policy.train(training)


def pose_errors(predicted: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Planar error in mm and wrapped yaw error in degrees for x, y, sin(yaw), cos(yaw)."""
    xy = 1000.0 * np.linalg.norm(predicted[:, :2] - target[:, :2], axis=1)
    angles = np.arctan2(predicted[:, 2], predicted[:, 3]) - np.arctan2(target[:, 2], target[:, 3])
    yaw = np.degrees(np.abs(np.arctan2(np.sin(angles), np.cos(angles))))
    return xy, yaw


def ridge_pose_probe(train, valid, test) -> dict:
    """Fit feature normalization and the ridge model on train, select alpha on valid."""

    def arrays(split):
        features, target, episodes, *_ = split
        return np.asarray(features, dtype=np.float64), np.asarray(target), np.asarray(episodes)

    features, labels, training_episodes = arrays(train)
    validation, validation_labels, validation_episodes = arrays(valid)
    test_features, targets, test_episodes = arrays(test)
    sets = [set(ids.tolist()) for ids in (training_episodes, validation_episodes, test_episodes)]
    if any(not group for group in sets) or sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("pose probe requires nonempty, disjoint episode seeds")
    mean, std = features.mean(axis=0), features.std(axis=0).clip(1e-6)
    design = (features - mean) / std
    center = labels.mean(axis=0)
    # Normalize the dot product by channel count so the alpha grid has comparable meaning across inputs.
    gram = (design @ design.T) / design.shape[1]
    eigvals, eigvecs = np.linalg.eigh(gram)
    proj = eigvecs.T @ (labels - center)
    valid_kernel = ((validation - mean) / std) @ design.T / design.shape[1]
    test_kernel = ((test_features - mean) / std) @ design.T / design.shape[1]
    candidates = {}
    for alpha in (0.1, 1.0, 10.0):
        coeff = eigvecs @ (proj / (eigvals.clip(0)[:, None] + alpha))
        xy, yaw = pose_errors(valid_kernel @ coeff + center, validation_labels)
        error = xy + yaw
        candidates[alpha] = (
            float(np.mean([error[validation_episodes == ep].mean() for ep in np.unique(validation_episodes)])),
            coeff,
        )
    alpha = min(candidates, key=lambda key: candidates[key][0])
    xy, yaw = pose_errors(test_kernel @ candidates[alpha][1] + center, targets)
    rows = []
    touched = np.asarray(test[3], dtype=bool)
    for phase, subset in (("all", np.ones(len(test_episodes), dtype=bool)), ("approach", ~touched), ("push", touched)):
        for episode in np.unique(test_episodes[subset]):
            keep = subset & (test_episodes == episode)
            rows.append(
                {
                    "episode": int(episode),
                    "phase": phase,
                    "frames": int(keep.sum()),
                    "position_mm": float(xy[keep].mean()),
                    "yaw_deg": float(yaw[keep].mean()),
                }
            )
    return {"alpha": alpha, "episodes": rows}
