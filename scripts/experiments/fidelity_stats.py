"""Noninferiority tests, Holm correction, paired power analysis and latency intervals. No GPU, no fitting.

    uv run python scripts/experiments/fidelity_stats.py SOURCE_RUNS TARGET_RUNS OUT.json

SOURCE_RUNS and TARGET_RUNS are the P2.1 layout read by ``fidelity_summary.outcomes``. The power table uses the
measured spread of start-quartet differences from those runs and reports every assumed scenario as assumed.

Units: outcomes are 0/100 per episode, so differences are percentage points (pp). One quartet is four related
starts. A comparison resamples quartets after averaging over training seeds and views, as ``paired_act.paired`` does.
"""

import argparse
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from sensor_sim.utils.files import write_json

Z = NormalDist().inv_cdf
DRAWS = 10000


def quartets(a, b, starts):
    """Mean difference per start quartet, averaged over seed and view. Same checks as ``paired_act.paired``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ids = np.asarray(starts)
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[2] != len(ids)
        or len(ids) < 8
        or len(ids) % 4
        or ids[0] % 4
        or not np.array_equal(ids, np.arange(ids[0], ids[0] + len(ids)))
    ):
        raise ValueError("expected (seed, view, start) arrays over contiguous full quartets")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("missing outcome")
    return (a - b).mean((0, 1)).reshape(-1, 4).mean(1)


def noninferiority(a, b, starts, margin, *, seed=17):
    """One-sided test of H0: mean(a - b) <= -margin, by the grouped percentile bootstrap.

    ``p`` is (1 + draws at or below -margin) / (1 + draws). The 95% lower bound clearing -margin is the same decision
    as p < 0.025 up to bootstrap resolution. Not clearing it is inconclusive, not a demonstrated loss.
    """
    if not margin > 0:
        raise ValueError("margin must be positive")
    g = quartets(a, b, starts)
    rng = np.random.default_rng(seed)
    draws = g[rng.integers(len(g), size=(DRAWS, len(g)))].mean(1)
    lcb = float(np.percentile(draws, 2.5))
    return dict(
        mean=float(g.mean()),
        lcb=lcb,
        margin=float(margin),
        p=float((1 + (draws <= -margin).sum()) / (1 + DRAWS)),
        verdict="noninferior" if lcb > -margin else "inconclusive",
    )


def holm(pvalues, alpha=0.05):
    """Holm step-down adjustment within one preregistered family. Returns adjusted p and rejection per name."""
    if not pvalues:
        raise ValueError("empty family")
    if not all(0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("p outside [0, 1]")
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m = len(order)
    out = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = dict(p=pvalues[k], adjusted=running, reject=running <= alpha)
    return out


def power(sigma, quartet_count, margin, *, effect=0.0, alpha=0.025, family=1):
    """Normal approximation: probability that the lower bound clears -margin when the true difference is ``effect``.

    ``alpha`` is one-sided. ``family`` > 1 plans for the first Holm step (alpha / family), the conservative case.
    """
    z = Z(1 - alpha / family)
    return NormalDist().cdf((effect + margin) * math.sqrt(quartet_count) / sigma - z)


def required_quartets(sigma, margin, *, effect=0.0, target=0.8, alpha=0.025, family=1):
    """Smallest quartet count reaching ``target`` power under the normal approximation."""
    if not (sigma > 0 and effect + margin > 0 and 0 < target < 1):
        raise ValueError("sigma and effect + margin must be positive")
    z = Z(1 - alpha / family) + Z(target)
    return math.ceil((z * sigma / (effect + margin)) ** 2)


def simulated_power(groups, quartet_count, margin, *, effect=0.0, reps=400, inner=1000, seed=411):
    """Resample observed quartet differences, centred and shifted to ``effect``, and run the bootstrap test itself.

    Checks the normal approximation on the real, discrete outcome distribution.
    """
    g = np.asarray(groups, float)
    g = g - g.mean() + effect
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        sample = g[rng.integers(len(g), size=quartet_count)]
        draws = sample[rng.integers(quartet_count, size=(inner, quartet_count))].mean(1)
        hits += np.percentile(draws, 2.5) > -margin
    return hits / reps


def simulated_required(groups, margin, *, start, target=0.8, step=1.05, **kwargs):
    """Smallest quartet count, searched upward from ``start`` in 5% steps, whose simulated power reaches ``target``."""
    n = start
    while simulated_power(groups, n, margin, **kwargs) < target:
        n = max(n + 1, math.ceil(n * step))
        if n > 20 * start:
            raise ValueError("no convergence")
    return n


def sigma_for(discordance, design_effect, episodes_per_quartet=24):
    """Spread (pp) of a quartet mean when the arms disagree on a fraction ``discordance`` of paired episodes.

    Assumes no net effect, so each paired episode difference has variance ``discordance`` (in units of 1).
    ``design_effect`` inflates for correlation among the seeds and views of one start.
    """
    return 100 * math.sqrt(design_effect * discordance / episodes_per_quartet)


def latency_interval(ms, *, seed=17):
    """Median and p95 with 95% bootstrap intervals over observations (treated as independent)."""
    x = np.asarray(ms, float)
    if x.ndim != 1 or len(x) < 10 or not np.isfinite(x).all():
        raise ValueError("need at least ten finite timings")
    rng = np.random.default_rng(seed)
    sample = x[rng.integers(len(x), size=(DRAWS, len(x)))]
    out = {}
    for name, q in (("median", 50), ("p95", 95)):
        draws = np.percentile(sample, q, axis=1)
        out[name] = [float(np.percentile(x, q)), *np.percentile(draws, [2.5, 97.5]).tolist()]
    return out


def plan(values_by_mode, starts, *, margins=(2.5, 5.0), families=(1, 4, 8)):
    """Power table from measured P2.1 quartets plus labelled assumed discordance scenarios."""
    measured = {}
    effects = []
    for mode, values in values_by_mode.items():
        s = values[..., 0]
        a, b = s[:, :, 1], s[:, :, 0]
        g = quartets(a, b, starts)
        discordance = float(((a - b) != 0).mean())
        deff = (g.std(ddof=1) / sigma_for(discordance, 1.0)) ** 2
        effects.append(deff)
        measured[mode] = dict(
            success_reference_pp=float(b.mean()),
            success_target_pp=float(a.mean()),
            discordance=discordance,
            quartets=len(g),
            sigma_pp=float(g.std(ddof=1)),
            design_effect=float(deff),
            groups=g.tolist(),
        )
    deff = float(np.mean(effects))
    scenarios = {f"measured_{m}": (r["sigma_pp"], "measured", r["groups"]) for m, r in measured.items()}
    for d in (0.25, 0.4):
        scenarios[f"assumed_discordance_{d:g}"] = (sigma_for(d, deff), "assumed", None)
    rows = []
    for name, (sigma, basis, groups) in scenarios.items():
        for margin in margins:
            for family in families:
                n = required_quartets(sigma, margin, family=family)
                row = dict(
                    scenario=name,
                    basis=basis,
                    sigma_pp=sigma,
                    margin_pp=margin,
                    family=family,
                    quartets=n,
                    starts=4 * n,
                    episodes_per_arm=4 * n * 6,
                    power_at_32=power(sigma, 32, margin, family=family),
                )
                if groups is not None and family == 1:
                    row["simulated_power_at_required"] = simulated_power(groups, n, margin)
                    row["simulated_quartets"] = simulated_required(groups, margin, start=n)
                    row["simulated_power_at_32"] = simulated_power(groups, 32, margin)
                rows.append(row)
    return dict(
        measured=measured,
        pooled_design_effect=deff,
        rule="one-sided alpha 0.025 (95% lower bound), 80% power, true difference 0, Bonferroni-first Holm step",
        rows=rows,
    )


if __name__ == "__main__":
    from scripts.experiments.fidelity_summary import IDS, outcomes

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "target", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = {mode: outcomes(args.source, args.target, mode)[0] for mode in ("s0_rgb", "stokes")}
    result = plan(data, IDS)
    for r in result["rows"]:
        if r["family"] == 1:
            print(r["scenario"], r["margin_pp"], r["quartets"], r.get("simulated_quartets"), flush=True)
    write_json(args.out, result, indent=2)
