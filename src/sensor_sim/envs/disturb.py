"""Sideways shoves during collect, so the demos show the expert correcting a miss.

As in DART (Laskey et al. 2017), noise goes into the executed action and the
label stays the expert's action. Without it every demo is already lined up with
the T by the time it matters, and a policy never sees an off-line hand.
"""

from __future__ import annotations

import numpy as np

# Shoves start within the first this many control steps: the approach from the view pose takes about 20.
WINDOW_STEPS = 16
# No shove once the pinch is this close to the park radius, so it cannot knock the T.
KEEP_CLEAR_M = 0.03


class ApproachShoves:
    """``count`` seeded shoves of ``steps`` actions each, along the crossbar, up to ``offset_m`` per action."""

    def __init__(self, seed: int, *, offset_m: float, steps: int, count: int) -> None:
        # Stream 3: the T jitter uses 1 and the hand jitter 2.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3]))
        self.offsets = np.zeros(WINDOW_STEPS + int(steps))
        if offset_m > 0.0:
            slot = WINDOW_STEPS / max(int(count), 1)
            for index in range(int(count)):
                # One shove per slot, so two never add up.
                latest = max(slot - int(steps), 0.0)
                start = int(index * slot + rng.uniform(0.0, latest + 1e-9))
                size = float(rng.uniform(0.5, 1.0)) * float(offset_m) * float(rng.choice([-1.0, 1.0]))
                self.offsets[start : start + int(steps)] = size

    def __call__(self, step: int, packet: dict, action: np.ndarray) -> np.ndarray:
        """``action`` with this step's shove added, or unchanged."""
        action = np.asarray(action, dtype=np.float32)
        if step >= len(self.offsets) or self.offsets[step] == 0.0:
            return action
        from sensor_sim.tasks.place_t.expert import CONTACT_FORCE_N, DEFAULT_PARK_OFFSET_M, pinch_world

        force = max(float(packet.get("tee_force_peak_n", 0.0)), float(packet.get("finger_force_peak_n", 0.0)))
        gap = float(np.linalg.norm(pinch_world(packet["hand_pose"]) - np.asarray(packet["t_position"])))
        if force >= CONTACT_FORCE_N or gap < float(packet.get("park_offset_m", DEFAULT_PARK_OFFSET_M)) + KEEP_CLEAR_M:
            return action
        yaw = float(packet["t_yaw"])
        shoved = action.copy()
        shoved[:2] += (self.offsets[step] * np.array([np.cos(yaw), np.sin(yaw)])).astype(np.float32)
        return shoved
