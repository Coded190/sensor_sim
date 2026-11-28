"""Write the light, opacity, and placeholder summary of a raw USDC. The stage is not saved."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pxr import Usd

from sensor_sim.scene_gen.usd_export_summary import summarize_usd_export


def main() -> None:
    usd_path = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SystemExit(f"reason=usd_open path={usd_path}")
    summary = summarize_usd_export(stage)
    summary["usd"] = str(usd_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=raw_usd_summary lights={len(summary['lights'])} "
        f"placeholders={len(summary['placeholder_meshes'])} "
        f"oven={len(summary['oven_meshes'])} "
        f"materialx={len(summary['materialx_surfaces'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
