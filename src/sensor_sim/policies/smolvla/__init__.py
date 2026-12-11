"""SmolVLA (LeRobot) as an RGB-only baseline, run in a LeRobot worker process."""

from __future__ import annotations

from sensor_sim.policies.base import POLICIES, PolicyEntry


def _entry() -> PolicyEntry:
    from sensor_sim.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from sensor_sim.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    return PolicyEntry(config=SmolVLAConfig, policy=SmolVLAPolicy, action_steps=8, forwards_per_chunk=1)


POLICIES.register("smolvla")(_entry())
