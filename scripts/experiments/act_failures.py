"""Descriptive paired rollout diagnostics. Never count repeated starts as independent."""

import json
import sys
from pathlib import Path

import numpy as np

from sensor_sim.eval.trace import CONTACT_N


def summarize(rows):
    def median(key):
        a = [r[key] for r in rows if r[key] is not None]
        return round(float(np.median(a)), 3) if a else None

    return dict(
        n=len(rows),
        success=sum(r["success"] for r in rows),
        ever80=sum(r["peak_coverage"] >= 0.8 for r in rows),
        **{
            k: median(k)
            for k in (
                "arrival_mm",
                "lateral_mm",
                "along_mm",
                "contact_steps",
                "last_contact_step",
                "yaw_error_deg",
                "after_peak_mm",
                "yaw_command_saturated",
                "first_contact_step",
                "contact_spans",
            )
        },
    )


def review(root):
    for mat in ["plastic", "matte"]:
        for role in ["s0_rgb", "stokes"]:
            rows = []
            for view in ["left", "right"]:
                folder = root / f"raised-{mat}-{view}"
                for seed in range(3):
                    suffix = f"kitchen1/physical/{role}/act/seed{seed}"
                    data = json.loads((folder / "eval" / f"{suffix}.json").read_text())["episodes"]
                    with np.load(folder / "traces" / f"{suffix}.npz") as f:
                        pos, contact, cov, ids = [f[k] for k in ("t_m", "contact_n", "coverage", "seed")]
                    assert len(data) == 128
                    for i, r in enumerate(data):
                        assert r["seed"] == ids[i] == 30000 + i
                        on = contact[i] >= CONTACT_N
                        peak = np.argmax(cov[i])
                        rows.append(
                            dict(
                                r,
                                view=view,
                                direction=r["start"]["direction"],
                                arrival_mm=abs(r["arrival"]["lateral_m"]) * 1000 if r["arrival"] else None,
                                lateral_mm=abs(r["across_error_m"]) * 1000,
                                along_mm=r["along_error_m"] * 1000,
                                after_peak_mm=1000 * np.linalg.norm(pos[i, -1] - pos[i, peak]),
                                contact_spans=np.count_nonzero(on & ~np.r_[False, on[:-1]]),
                            )
                        )
            yield (
                mat,
                role,
                {
                    field + "_" + k: summarize([r for r in rows if r[field] == k])
                    for field in ["direction", "view", "outcome"]
                    for k in sorted({r[field] for r in rows})
                },
            )


if __name__ == "__main__":
    print(json.dumps(list(review(Path(sys.argv[1]))), indent=2))
