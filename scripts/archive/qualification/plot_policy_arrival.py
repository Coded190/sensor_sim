"""Draw the policy-arrival bar charts from timing.json.

Entry point:

    .venv/bin/python scripts/qualification/plot_policy_arrival.py \\
        reports/policy/policy_arrival/kitchen1/timing.json \\
        reports/policy/policy_arrival/kitchen1.png

Call chain: this script, ``policy_arrival.draw_arrival_chart``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.policy_arrival import draw_arrival_chart


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: plot_policy_arrival.py timing.json figure.png")
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    figure = draw_arrival_chart(report)
    destination = Path(sys.argv[2])
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    print(f"event=chart path={destination} scene={report.get('scene')}", flush=True)


if __name__ == "__main__":
    main()
