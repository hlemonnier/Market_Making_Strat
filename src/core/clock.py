"""Clock abstraction to support both live and replay mode."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Protocol


class Clock(Protocol):
    """Protocol for objects capable of returning monotonic timestamps."""

    def now(self) -> datetime:  # pragma: no cover - interface definition
        ...


class LiveClock(ABC):
    """Default wall-clock implementation."""

    @staticmethod
    def now() -> datetime:
        return datetime.now(tz=timezone.utc)


class ReplayClock:
    """Deterministic clock advanced by the replayer."""

    def __init__(self, *, start: datetime | None = None) -> None:
        self._current = start or datetime.now(tz=timezone.utc)

    def seed(self, value: datetime) -> None:
        self._current = value

    def advance(self, value: datetime) -> None:
        self._current = value

    def now(self) -> datetime:
        return self._current


__all__ = ["Clock", "LiveClock", "ReplayClock"]
