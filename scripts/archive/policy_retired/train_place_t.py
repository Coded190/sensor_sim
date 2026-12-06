"""Retired. The place_t trainer is the closed-loop entry.

    PYTHONPATH=src python scripts/policy/run_closed_loop.py train --version physical
"""

from __future__ import annotations

import sys


def main() -> None:
    print("reason=retired entry=scripts/policy/run_closed_loop.py", flush=True)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
    sys.exit(2)
