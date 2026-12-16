"""Atomic training restart state, separate from deployment weights."""

import random

import numpy as np
import torch

from sensor_sim.errors import ClosedLoopError
from sensor_sim.utils.files import atomic_path


def save_boundary(path, identity, step, policy, optimizer, schedule, sampler, log):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()  # noqa: NPY002  Restore the process-wide legacy RNG used by dependencies.
    state = {
        "schema": 1,
        "identity": identity,
        "step": step,
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "schedule": schedule.state_dict(),
        "sampler": sampler.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
        "log": log.snapshot(),
    }
    with atomic_path(path) as temp:
        torch.save(state, temp)


def restore(path, identity, policy, optimizer, schedule, sampler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1 or state["identity"] != identity or len(state["cuda"]) != torch.cuda.device_count():
        raise ClosedLoopError(f"reason=resume_mismatch path={path}")
    policy.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    sampler.set_state(state["sampler"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    algorithm, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))  # noqa: NPY002
    return state["step"], state["log"]
