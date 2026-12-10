"""Control-loop clock: physics and control rates, action chunking, and real-time budgets."""

from __future__ import annotations

PHYSICS_DT = 0.002


PHYSICS_HZ = 500


CONTROL_HZ = 20


STEP_BUDGET_S = 1.0 / CONTROL_HZ


CONTROL_TICKS = PHYSICS_HZ // CONTROL_HZ


EPISODE_STEPS = 100


CHUNK = 8


CHUNK_BUDGET_S = CHUNK / CONTROL_HZ


# LeRobot-style execution horizon: ACT plays the full chunk before the next
# observation.
ACT_ACTION_STEPS = 8


# After a complete ObsPacket is in hand, sample_chunk must finish in one control step.
POLICY_BUDGET_S = STEP_BUDGET_S


def action_steps_for_policy(kind: str) -> int:
    """How many predicted actions to execute before the next observation."""
    if kind == "act":
        return ACT_ACTION_STEPS
    from sensor_sim.policies.base import POLICIES

    return POLICIES.get(kind).action_steps


def model_call_hz(kind: str) -> float:
    """Observation / sample_chunk rate while control runs at CONTROL_HZ."""
    return float(CONTROL_HZ) / float(action_steps_for_policy(kind))


def chunk_budget_s(kind: str) -> float:
    """Embodiment window: Ta control steps at CONTROL_HZ (sensors may finish while the chunk runs)."""
    return float(action_steps_for_policy(kind)) / float(CONTROL_HZ)


def observation_budget_s(kind: str) -> float:
    """Alias for chunk_budget_s (legacy name)."""
    return chunk_budget_s(kind)


def policy_budget_s() -> float:
    """Max wall time for sample_chunk after a complete ObsPacket is ready."""
    return float(POLICY_BUDGET_S)


def free_sensor_s(kind: str, policy_call_s: float) -> float:
    """Time left in the chunk window after a measured policy forward.

    ``chunk_budget_s(kind) - policy_call_s``. Positive means sensors still have
    wall time before the next replan; negative means the model call alone overran
    the embodiment window. Uses the measured call, not ``policy_budget_s``.
    """
    return float(chunk_budget_s(kind)) - float(policy_call_s)


def net_forwards_per_chunk(kind: str) -> int:
    """ACT: one forward pass per chunk."""
    if kind == "act":
        return 1
    from sensor_sim.policies.base import POLICIES

    return POLICIES.get(kind).forwards_per_chunk


def realtime_chunk_ok(age_s: float, kind: str) -> int:
    """1 when observation age is within the chunk embodiment budget."""
    return int(float(age_s) <= chunk_budget_s(kind))


def realtime_replan_ok(replan_stall_s: float) -> int:
    """1 when empty-queue stall is policy-forward scale (not a cold sensor start)."""
    return int(float(replan_stall_s) <= policy_budget_s())
