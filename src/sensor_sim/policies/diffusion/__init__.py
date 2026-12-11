"""Diffusion policy on the wrist sensors: ACT's encoders plus an 8-step denoiser."""

from __future__ import annotations

from sensor_sim.policies.base import POLICIES, PolicyEntry


def _entry() -> PolicyEntry:
    from sensor_sim.policies.diffusion.configuration_diffusion import DiffusionConfig
    from sensor_sim.policies.diffusion.modeling_diffusion import DiffusionPolicy

    return PolicyEntry(config=DiffusionConfig, policy=DiffusionPolicy, action_steps=8, forwards_per_chunk=8)


POLICIES.register("diffusion")(_entry())
