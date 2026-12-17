"""Simultaneous linear analyzer taps. Assumed gains, no hardware calibration."""

import numpy as np

from sensor_sim.sensors.policy_inputs import polarization_input


def analyzer(raw, gain=None, read=0.0, well=65535.0, seed: int | list[int] = 0):
    """Simultaneous linear analyzers, independent electrons per radiance unit."""
    s, q, u = np.asarray(raw, dtype=float)
    taps = np.stack([s + q, s + u, s - q, s - u]) * 0.5
    if gain is not None:
        if gain <= 0 or read < 0 or well <= 0:
            raise ValueError("invalid analyzer")
        rng = np.random.default_rng(seed)
        electrons = rng.poisson(np.maximum(taps, 0) * gain) + rng.normal(0, read, taps.shape)
        taps = electrons.clip(0, well) / gain
    a, b, c, d = taps
    restored = np.stack([taps.sum(0) * 0.5, a - c, b - d])
    return restored, polarization_input(restored)


def noisy_film(film, gain, seed):
    """Linear polarimeter without circular sensitivity. Independent shot and 2 e- RMS read noise."""
    output = film.copy()
    raw = np.stack([film[..., i : i + 3] for i in (3, 6, 9)])
    restored, _ = analyzer(raw, gain, read=2, seed=[seed, 319])
    for i, channel in zip((3, 6, 9), restored, strict=True):
        output[..., i : i + 3] = channel
    output[..., 12:15] = 0
    return output
