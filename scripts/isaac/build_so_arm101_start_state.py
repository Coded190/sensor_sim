"""Search the SO-ARM101 mount and write one ready-posture artifact.

This process does not start Isaac. The project interpreter runs it with
``LD_LIBRARY_PATH`` and ``PYTHONPATH`` unset.
"""

from __future__ import annotations

from sensor_sim.scene_gen.start_state import build_start_state


def main() -> int:
    artifact = build_start_state()
    status = artifact.get("status")
    print(f"event=build_start_state status={status} reason={artifact.get('reason')}", flush=True)
    return 0 if status == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
