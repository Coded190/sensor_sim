"""Errors raised when the closed loop refuses a shortcut or a missing input."""

from __future__ import annotations


class ClosedLoopError(RuntimeError):
    """The closed loop refused a shortcut."""
