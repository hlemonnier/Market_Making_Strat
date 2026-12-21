"""Cursor utilities for replaying multiple feeds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class ReplayCursor:
    symbol: str
    venue: str
    last_event_ts: datetime | None = None


__all__ = ["ReplayCursor"]
