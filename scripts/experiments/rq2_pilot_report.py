"""Within-stack ACT pilot. One evaluation quartet cannot supply cluster uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np

from sensor_sim.training.jobs import weights_hash


def report(root):
    starts = {}
    records = {}
    for version, spp in [("physical", 32), ("approximate", 32), ("approximate", 1)]:
        base = root / str(spp)
        obs = base / "episodes/kitchen1"
        summary = json.loads((obs / "collect_summary.json").read_text())
        assert [e["seed"] for e in summary["episodes"]] == [20000, 20001, 20002, 20003]
        assert all(e["success"] for e in summary["episodes"])
        with np.load(obs / "observations.npz") as z:
            pol = z[version + "_polarization"].astype(float)
            assert np.isfinite(pol).all() and pol.shape == (500, 3, 128, 128)
        results = []
        for seed in range(3):
            suffix = f"kitchen1/{version}/stokes/act/seed{seed}"
            final = base / "checkpoints" / suffix / "final"
            m = json.loads((final / "metrics.json").read_text())
            a = json.loads((base / "eval" / f"{suffix}.json").read_text())
            assert m["steps"] == 500 and m["weights_sha256"] == weights_hash(final)
            assert a["study"] == dict(
                train_seed=seed, demos=4, modality_dropout=0.0, dropped=[], challenge="raised-plastic-left"
            )
            assert a["version"] == version and m["version"] == version
            assert m["provenance"]["observations"]["settings"]["spp"] == spp
            assert a["provenance"]["target"]["observations_sha256"] == m["provenance"]["observations_sha256"]
            episodes = a["episodes"]
            assert [e["seed"] for e in episodes] == list(range(20016, 20020))
            for e in episodes:
                assert starts.setdefault(e["seed"], e["start"]) == e["start"]
            results.append(
                dict(
                    seed=seed,
                    fit_s=m["train_seconds"],
                    weights=m["weights_sha256"],
                    plan=a["plan"],
                    warm_sensor_ms=float(np.median([e["sensor_seconds"][1:] for e in episodes])) * 1000,
                    **{
                        key: float(np.mean([e[key] for e in episodes]))
                        for key in ["success", "coverage", "position_error_m", "yaw_error_deg"]
                    },
                )
            )
        records[f"{version}{spp}"] = dict(dolp_mean=float(pol[:, 0].mean()), runs=results)
    for a, b in [("physical32", "approximate32"), ("approximate32", "approximate1")]:
        records[f"{a}-{b}"] = {
            k: [x[k] - y[k] for x, y in zip(records[a]["runs"], records[b]["runs"], strict=True)]
            for k in ["success", "coverage", "position_error_m", "yaw_error_deg"]
        }
    return records


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
