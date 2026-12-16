"""Compare aligned outcome arrays. Axes are training seed, view, start."""

import numpy as np


def paired(a, b, starts, *, shared, seed=411):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ids = np.asarray(starts)
    if (
        a.shape != b.shape
        or a.shape != (3, 2, len(ids))
        or len(ids) < 8
        or len(ids) % 4
        or not np.array_equal(ids, np.arange(ids[0], ids[0] + len(ids)))
        or ids[0] % 4
    ):
        raise ValueError("expected contiguous full direction blocks")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("missing outcome")
    delta = a - b
    rng = np.random.default_rng(seed)
    groups = delta.mean((0, 1)).reshape(-1, 4)
    n = len(groups)
    if shared:
        draws = groups.mean(1)[rng.integers(n, size=(10000, n))].mean(1)
    else:
        draws = groups[rng.integers(n, size=(10000, n, 4)), np.arange(4)].mean((1, 2))
    ci = np.percentile(draws, [2.5, 97.5])
    effects = delta.mean((1, 2))
    return dict(
        mean=float(delta.mean()),
        interval=ci.tolist(),
        per_seed=effects.tolist(),
        wins=(delta > 0).sum((1, 2)).tolist(),
        losses=(delta < 0).sum((1, 2)).tolist(),
        gain=bool(ci[0] > 0 and min(effects) > 0),
    )


def compare(roles, starts, *, shared):
    base, intact, trained, missing, protected = (
        roles[k] for k in ("rgb", "intact", "dropout", "missing", "dropout_missing")
    )
    results = {
        name: paired(a, b, starts, shared=shared)
        for name, a, b in (
            ("primary", intact, base),
            ("intact_cost", trained, intact),
            ("missing_benefit", protected, missing),
            ("removal", missing, intact),
            ("trained_removal", protected, trained),
        )
    }
    results["promote_dropout"] = results["missing_benefit"]["gain"] and results["intact_cost"]["interval"][0] > -0.05
    return results
