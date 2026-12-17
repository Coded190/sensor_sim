"""Isolated offline sensor experiments. Never mutate a training stream."""

import numpy as np

from sensor_sim.sensors.methods import ITOF_HZ, SPEED_OF_LIGHT, event_log_level, ideal_event_counts
from sensor_sim.sensors.policy_inputs import polarization_input


def analyzer(raw, gain=None, read=0.0, well=65535.0, seed=0):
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


def phasor(ranges, amplitudes):
    """Path lengths expressed as equivalent one-way metres at 20 MHz."""
    period = SPEED_OF_LIGHT / (2 * ITOF_HZ)
    r, a = np.broadcast_arrays(np.asarray(ranges, float), np.asarray(amplitudes, float))
    good = np.isfinite(r) & np.isfinite(a) & (a > 0) & (r > 0)
    z = np.sum(np.where(good, a, 0) * np.exp(2j * np.pi * np.where(good, r, 0) / period), axis=0)
    return np.where(abs(z) > 1e-10, (np.angle(z) / (2 * np.pi) % 1) * period, np.nan), abs(z)


def events(path, n, exposure=0.001):
    """Causal box exposure ending at each sample of a 50 ms trajectory."""
    dt = 0.05 / n
    if not 0 <= exposure <= dt:
        raise ValueError("exposure crosses a subframe")

    def frame(t):
        return np.mean([path(max(0, t - exposure * (k + 0.5) / 8)) for k in range(8)], axis=0)

    ref = event_log_level(frame(0))
    records = []
    for i in range(1, n + 1):
        pos, neg, ref = ideal_event_counts(ref, frame(i * dt))
        records.append((i * dt, pos, neg))
    return records


def playback(costs, available, delay=0.0, period=0.05):
    """FIFO single worker, plan every eight ticks. Return latest completed plan and its age."""
    costs = np.asarray(costs, float)
    if len(costs) != len(available) or np.any(costs < 0) or not np.isfinite(costs).all() or delay < 0:
        raise ValueError("bad trace")
    end = 0.0
    queue = []
    for i in range(0, len(costs), 8):
        start = i * period
        end = max(start + delay, end) + costs[i]
        queue.append((end, i, available[i]))
    rows = []
    for i in range(len(costs)):
        ready = [q for q in queue if q[0] <= i * period]
        if not ready:
            rows.append((i, None, None, "waiting"))
            continue
        _, j, valid = ready[-1]
        rows.append((i, j, (i - j) * period, "stale" if i - j >= 8 else "available" if valid else "masked"))
    return rows


def stereo(left, right, fov, baseline):
    """Rectified horizontal pair. Consistency and uniqueness before ray conversion."""
    from scipy.ndimage import uniform_filter

    h, w = left.shape[:2]
    f = w / (2 * np.tan(np.deg2rad(fov) / 2))
    y, x = np.indices((h, w))

    def solve(a, b):
        costs = []
        for d in range(min(int(np.ceil(f * baseline / 0.07)) + 2, w - 6)):
            c = uniform_filter(abs(a.astype(float) - np.roll(b.astype(float), d, axis=1)).mean(2), 7)
            c[:, : d + 3] = np.inf
            c[:, -3:] = np.inf
            c[:3] = c[-3:] = np.inf
            costs.append(c)
        vol = np.stack(costs)
        n = vol.argmin(0)
        first, second = np.partition(vol, 1, axis=0)[:2]
        valid = (n > 0) & (n < len(costs) - 1) & np.isfinite(second) & (first < 0.9 * second)

        # Fit a fractional translation on both sides of the winning match.
        # Interpolate the sharper patch. A parabola through discrete SAD
        # values biases the result towards integer disparities.
        def mean(t):
            return uniform_filter(t.mean(2), 7)

        a, b = a.astype(float), b.astype(float)
        offset = np.zeros_like(first)
        best = np.full_like(first, np.inf)
        for d in np.unique(n[valid]):
            aligned = np.roll(b, int(d), axis=1)
            diff = a - aligned
            for sign in (-1, 1):
                for src, residual, direction in ((a, -diff, -sign), (aligned, diff, sign)):
                    gradient = np.roll(src, direction, axis=1) - src
                    cross = mean(residual * gradient)
                    power = mean(gradient**2)
                    fraction = np.clip(cross / np.maximum(power, 1e-12), 0, 0.5)
                    # The constant squared residual cancels across the four fits.
                    error = fraction**2 * power - 2 * fraction * cross
                    update = (n == d) & (error < best)
                    best[update] = error[update]
                    offset[update] = sign * fraction[update]
        return np.where(valid, n + offset, np.nan)

    dl = solve(left, right)
    dr = solve(right[:, ::-1], left[:, ::-1])[:, ::-1]
    valid = np.abs(dl - dr[y, (x - np.rint(np.nan_to_num(dl)).astype(int)).clip(0, w - 1)]) < 1
    distance = np.sqrt(f * f + (x + 0.5 - w / 2) ** 2 + (y + 0.5 - h / 2) ** 2)
    return np.where(valid, baseline * distance / dl, np.nan)


def run(folder):
    from scipy.ndimage import shift

    from sensor_sim.sensors.base import STEREO_BASELINE_M

    for w in (128, 256):
        f = w / (2 * np.tan(np.deg2rad(77.3) / 2))
        y, x = np.indices((w, w))
        left = np.random.default_rng(w).random((w, w, 3))
        for z in (0.15, 0.3, 0.6):
            d = f * STEREO_BASELINE_M / z
            right = shift(left, (0, -d, 0), order=1)
            pred = stereo(left, right, 77.3, STEREO_BASELINE_M)
            truth = z * np.sqrt(1 + ((x + 0.5 - w / 2) ** 2 + (y + 0.5 - w / 2) ** 2) / f**2)
            shared = (x >= d + 3) & (x < w - 3) & (y >= 3) & (y < w - 3)
            err = np.abs(pred - truth)[shared] * 1000
            print("plane", w, z, d, np.isfinite(err).mean(), np.nanpercentile(err, [50, 95]))
    for n in [1, 2, 4, 8, 16, 32, 64]:

        def path(t):
            return np.where(np.abs(np.arange(64) - t * 1200) < 6, 0.8, 0.1)

        records = events(path, n, 0.0005)
        print(
            "events",
            n,
            *[sum(r[j].sum() for r in records) for j in (1, 2)],
            next((r[0] for r in records if r[1][32]), None),
        )
    for distance, amp in [([0.3], [1]), ([0.3, 0.5], [1, 0.2]), ([0.3, 0.6], [0.1, 1]), ([8], [1]), ([0], [1])]:
        print("phasor", distance, amp, phasor(distance, amp))
    for file in sorted(folder.glob("*-0.npz")):
        with np.load(file) as a:
            print(
                "timing",
                file.name,
                np.percentile(a["latency"][1:] * 1000, [50, 95, 99]),
                np.mean(a["latency"][1:] > 0.05),
            )
            if not a["inside"].any():
                continue
            for gain in (None, 1e5, 1e4, 1e3):
                pol = np.stack([analyzer(raw, gain, 2, seed=i)[1][1:] for i, raw in enumerate(a["raw"])]).transpose(
                    0, 2, 3, 1
                )
                gap = np.linalg.norm(np.median(pol[:, a["inside"]], 1) - np.median(pol[:, a["ring"]], 1), axis=1)
                noise = np.sqrt(pol[:, a["inside"]].var(0, ddof=1).mean())
                print("analyzer", file.name, gain, gap.mean(), noise, gap.mean() / noise)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    run(Path(sys.argv[1]))
