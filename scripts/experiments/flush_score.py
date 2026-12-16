"""Score two known sites against their surroundings without seeing either counterfactual."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


def scores(image, sites):
    result = []
    for m in sites:
        if not m.any():
            raise ValueError("site outside frame")
        ref = binary_dilation(m, iterations=7) & ~binary_dilation(m, iterations=3) & ~sites.any(0)
        result.append(np.linalg.norm(np.median(image[m], 0) - np.median(image[ref], 0)))
    return np.array(result)


def analyze(folder, start, count):
    for view in ("nominal", "oblique"):
        for stage in range(1 if start == 25000 else 2):
            rows = []
            for seed in range(start, start + count):
                frames = []
                for label in (0, 1, -1):
                    with np.load(folder / f"{seed}-{view}-{stage}-{label}.npz") as a:
                        frames.append(dict(a))
                left, right, blank = frames
                for label, f in enumerate((left, right)):
                    roi = f["roi"]
                    if not all(np.isfinite(a).all() for a in f.values()):
                        raise ValueError("nonfinite frame")

                    def correct(key, label=label, f=f, roi=roi):
                        s = scores(f[key], roi)
                        return float(s[label] > s[1 - label]) + 0.5 * float(s[0] == s[1])

                    rows.append(
                        dict(
                            rgb=correct("rgb"),
                            pol=correct("pol"),
                            pol_repeat=correct("pol2"),
                            rgb_repeat=correct("rgb2"),
                            pixels=int(roi[label].sum()),
                            rgb_max=float(abs(left["rgb"] - right["rgb"]).max()),
                            rgb_repeat_max=float(abs(left["rgb2"] - right["rgb2"]).max()),
                            s0_max=float(abs(f["s0"] - blank["s0"]).max()),
                            rgb_blank=float(abs(f["rgb"] - blank["rgb"]).max()),
                            noise=float(abs(f["rgb"] - f["rgb2"]).mean()),
                            gap=float(scores(f["pol"], roi)[label]),
                            null=float(scores(blank["pol"], roi)[label]),
                        )
                    )
            print(
                json.dumps(
                    dict(
                        start=start,
                        count=count,
                        view=view,
                        stage=stage,
                        **{
                            k: float(func([r[k] for r in rows]))
                            for k in rows[0]
                            for func in [min if k == "pixels" else max if k.endswith(("max", "blank")) else np.mean]
                        },
                    )
                )
            )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
