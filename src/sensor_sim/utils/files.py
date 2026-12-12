"""Writes that a crash cannot leave half done."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """A temporary file in the same folder that replaces ``path`` only when the block succeeds.

    The grid skips a job whose output exists, so a truncated file would count as a finished cell.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".partial-{os.getpid()}-{path.name}")  # keeps the suffix for np.savez
    try:
        yield partial
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def write_json(path: Path, payload, *, indent: int | None = None) -> Path:
    with atomic_path(path) as partial:
        partial.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8")
    return Path(path)
