"""VisionSIM checks on prescribed optical paths and a moving image edge."""

import numpy as np
from scripts.experiments.fidelity import phasor

from sensor_sim.sensors.emulated import _visionsim, event_records, itof_taps, phase_from_taps
from sensor_sim.sensors.measurements import ITOF_RANGE_M
from sensor_sim.sensors.methods import EVENT_DN_PER_RADIANCE


def mixed_taps(paths, simulate):
    """Accumulate active returns, adding ambient only once. Albedos include path losses except 1/r²."""
    return sum(
        itof_taps(np.array([r]), np.array([a]), simulate, ambient_power=0.05 if i == 0 else 0)
        for i, (r, a) in enumerate(paths)
    )


def exposure(path, t, duration):
    return np.mean([path(max(0, t - duration * (j + 0.5) / 8)) for j in range(8)], axis=0)


def validate():
    _visionsim()
    from visionsim.emulate.dvs.v2e.emulator import EventEmulator
    from visionsim.emulate.itof.simulation import simulate_measurements

    for label, paths in dict(
        plane=[(0.30, 0.5)],
        corner=[(0.30, 0.5), (0.50, 0.25)],
        glass=[(0.30, 0.02), (0.60, 0.8)],
        wrap=[(8.0, 0.5)],
        invalid=[(0.0, 0.5)],
    ).items():
        taps = mixed_taps(paths, simulate_measurements)
        amplitude = float(np.hypot(taps[0] - taps[2], taps[1] - taps[3]).item() / 2)
        measured = float(phase_from_taps(taps).item() * ITOF_RANGE_M) if amplitude > 1e-10 else np.nan
        expected, _ = phasor([r for r, _ in paths], [a / r**2 if r else 0 for r, a in paths])
        print(label, amplitude, measured, float(expected), flush=True)
        assert np.isclose(measured, expected, atol=0.001, equal_nan=True)

    def path(t):
        return np.tile(np.where(abs(np.arange(64) - t * 1200) < 6, 0.8, 0.1), (32, 1))

    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        ts = np.linspace(0, 0.05, n + 1)
        frames = [exposure(path, t, 0.0005) * EVENT_DN_PER_RADIANCE for t in ts]
        model = EventEmulator(seed=417, shot_noise_rate_hz=0)
        rows = event_records(frames, ts.tolist(), model.generate_events)
        on = rows[rows[:, 3] > 0]
        center = on[on[:, 0] == 32, 2]
        print("event", n, len(on), len(rows) - len(on), float(center.min()) if len(center) else None, flush=True)


if __name__ == "__main__":
    validate()
