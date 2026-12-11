"""ACT (Action Chunking with Transformers) on the wrist sensors."""

from __future__ import annotations

from sensor_sim.policies.base import POLICIES, PolicyEntry


def _entry() -> PolicyEntry:
    from sensor_sim.policies.act.configuration_act import ACTConfig
    from sensor_sim.policies.act.modeling_act import ACTPolicy

    return PolicyEntry(config=ACTConfig, policy=ACTPolicy)


POLICIES.register("act")(_entry())
