"""Propose one unmeasured, explicitly eligible setting. Never execute jobs or certify feasibility."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from sensor_sim.registry import load_registry, validate

FACTORS = ("render.film_px", "render.spp", "time.stack")


def domain():
    reg = load_registry()
    if errors := validate(reg):
        raise ValueError(errors)
    verified = reg.search["verified"]
    return list(itertools.product(*(verified[key] for key in FACTORS)))


def kernel(a, b):
    d = np.log2(a[:, None, :2].astype(float) / b[None, :, :2].astype(float))
    return np.exp(-0.5 * np.sum(d**2, axis=2) - 1.5 * (a[:, None, 2] != b[None, :, 2]))


def posterior(x, q, values, errors):
    scale = max(np.std(values), float(np.mean(errors)), 1e-6)
    cross = kernel(q, x)
    cov = kernel(x, x) + np.diag((errors / scale) ** 2 + 1e-6)
    w = np.linalg.solve(cov, cross.T)
    mu = values.mean() + w.T @ (values - values.mean())
    sd = scale * np.sqrt(np.maximum(1e-10, 1 - (cross * w.T).sum(axis=1)))
    return mu, sd


def propose(spec):
    allowed = set(domain())
    cases = [tuple(x) for x in spec["eligible"]]
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(c not in allowed or type(c[0]) is not int or type(c[1]) is not int for c in cases)
    ):
        raise ValueError("invalid eligible configurations")
    context = spec["context"]
    limits = spec["upper_bounds"]
    if (
        not context
        or not {"loss_pp", "p95_ms", "sensor_error"} <= limits.keys()
        or not np.isfinite(list(limits.values())).all()
    ):
        raise ValueError("missing context or limits")
    keys = ["cost_s", *limits]
    if "cost_s" in limits:
        raise ValueError("cost is the objective")
    rows = spec["observations"]
    seen = [tuple(r["case"]) for r in rows]
    if len(set(seen)) != len(seen) or not set(seen) <= set(cases) or any(r["context"] != context for r in rows):
        raise ValueError("unpaired context, duplicate or ineligible observation")
    q = [c for c in cases if c not in seen]
    if not q:
        return None
    if not rows:
        return dict(case=q[0], method="initial")
    x, z = np.array(seen, dtype=object), np.array(q, dtype=object)
    y, se = (np.array([[r[field][k] for k in keys] for r in rows], float) for field in ("mean", "se"))
    if not np.isfinite([y, se]).all() or (se < 0).any() or (y[:, 0] <= 0).any():
        raise ValueError("invalid measurement")
    if len(rows) < 4:
        return dict(case=q[int(kernel(z, x).max(1).argmin())], method="space filling")
    # Independent GP models. Inputs are paired losses, latency and error, all minimized.
    bounds = np.array(list(limits.values()))
    feasible = (y[:, 1:] + 1.96 * se[:, 1:] <= bounds).all(1)
    mu, sd = posterior(x, z, y[:, 0], se[:, 0])
    p = np.ones(len(q))
    for i, limit in enumerate(bounds, 1):
        m, s = posterior(x, z, y[:, i], se[:, i])
        p *= ndtr((limit - m) / s)
    if feasible.any():
        diff = y[feasible, 0].min() - mu
        u = diff / sd
        score = p * (diff * ndtr(u) + sd * np.exp(-u * u / 2) / np.sqrt(2 * np.pi))
    else:
        score = p
    j = int(score.argmax()) if score.max() > 0 else int(kernel(z, x).max(1).argmin())
    return dict(
        case=q[j],
        method="constrained EI" if feasible.any() else "feasibility search",
        predicted_feasibility=float(p[j]),
        predicted_cost_s=float(mu[j]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    print(json.dumps(propose(json.loads(parser.parse_args().spec.read_text())), allow_nan=False))
