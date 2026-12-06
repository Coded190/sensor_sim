"""Write recorded Principled constants onto an exported USDC.

Opacity is not changed. The blend is not opened. Usage:

    .venv/bin/python scripts/qualification/apply_principled_constants.py \
        scene.usdc export_census.json principled_constants.json restore_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pxr import Usd

from sensor_sim.scene_gen.restore_principled import assignments


def main() -> None:
    usd_path = Path(sys.argv[1]).resolve()
    census = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    records = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["materials"]
    report_path = Path(sys.argv[4]).resolve()
    stage = Usd.Stage.Open(str(usd_path))
    rows = assignments(census.get("objects") or census.get("blend_objects") or [], stage, records)
    stage.GetRootLayer().Save()
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    report = {
        "usd": str(usd_path),
        "opacity_policy": "unchanged",
        "counts": counts,
        "rows": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=principled_restore counts={counts}", flush=True)
    if counts.get("written", 0) == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
