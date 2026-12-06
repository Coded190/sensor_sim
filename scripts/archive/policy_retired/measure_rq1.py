"""Retired. RQ1 is the sensor clock in the closed-loop collect.

    PYTHONPATH=src python scripts/policy/run_closed_loop.py rq

``fast_seconds`` is the approximation of the wrist film. ``physical_seconds``
is the Mitsuba render plus the physical formulas. The policy forward is not
in either clock. Real-time means the median of frames 2 through the end is
at most 0.05 s.
"""

from __future__ import annotations


def main() -> None:
    print("reason=retired entry=scripts/policy/run_closed_loop.py command=rq", flush=True)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
