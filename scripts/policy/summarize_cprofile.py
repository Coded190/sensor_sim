"""Dump top cProfile rows next to eval.prof (snakeviz companion)."""
from __future__ import annotations
import argparse, pstats
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prof", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--n", type=int, default=40)
    args = p.parse_args()
    out = args.out or args.prof.with_suffix(".pstats.txt")
    stats = pstats.Stats(str(args.prof))
    stats.strip_dirs().sort_stats("cumulative")
    import io
    buf = io.StringIO()
    stats.stream = buf
    stats.print_stats(args.n)
    out.write_text(buf.getvalue(), encoding="utf-8")
    print(f"event=pstats_write path={out}", flush=True)
    print(f"event=snakeviz_hint cmd=snakeviz {args.prof}", flush=True)

if __name__ == "__main__":
    main()
