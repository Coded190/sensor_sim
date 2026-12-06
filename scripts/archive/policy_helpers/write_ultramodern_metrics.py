"""Write the ultramodern RQ1 file from the Cycles stereo timing.

The two-eye sum is the stereo arrival. Polarization and the v2e event camera
are not in this process, so those versions log ``reason=visionsim_missing``.
Depth MAE is absent because the depth AOV was not written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.sensor_metrics import benchmark_record, median_after_warmup  # noqa: E402


def main() -> None:
    folder = ROOT / "reports/rss_place_t/benchmarks/ultramodern"
    payload = json.loads((folder / "rgb_frames.json").read_text(encoding="utf-8"))
    frames = [float(value) for value in payload["frame_seconds"]]
    records = [benchmark_record("stereo", "physical", float("nan"), median_after_warmup(frames), frames)]
    records[0]["scene"] = "ultramodern"
    records[0]["device"] = payload.get("device", "optix")
    records[0]["spp"] = payload.get("spp")
    records[0]["resolution"] = payload.get("resolution")
    records[0]["mae_reason"] = "depth_aov_missing"
    for sensor in ("polarization", "imu", "itof", "events"):
        print(
            f"event=sensor_benchmark sensor={sensor} version=physical reason=visionsim_missing scene=ultramodern",
            flush=True,
        )
        records.append({"sensor": sensor, "version": "physical", "reason": "visionsim_missing", "scene": "ultramodern"})
        records.append({"sensor": sensor, "version": "fast", "reason": "visionsim_missing", "scene": "ultramodern"})
    print(
        "event=sensor_benchmark sensor=stereo version=fast reason=depth_aov_missing scene=ultramodern",
        flush=True,
    )
    records.append({"sensor": "stereo", "version": "fast", "reason": "depth_aov_missing", "scene": "ultramodern"})
    (folder / "metrics.json").write_text(
        json.dumps({"scene": "ultramodern", "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"event=sensor_benchmark_file path={folder / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
