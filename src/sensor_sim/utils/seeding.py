"""One place that seeds every random number generator a run uses."""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int, *, deterministic: bool = False) -> np.random.Generator:
    """Seed ``random``, NumPy's global state and torch (CPU and CUDA); return a NumPy generator.

    ``deterministic=True`` also asks torch for deterministic kernels, which is
    slower and fails loudly on operations that have no deterministic version.
    """
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 - code that still uses the legacy global state
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
    return np.random.default_rng(seed)
