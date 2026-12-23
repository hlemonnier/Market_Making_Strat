"""Clock abstraction to support both live and replay mode."""

from __future__ import annotations

import heapq
import itertools
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Protocol

Action = Callable[[], Awaitable[None]]


class Clock(Protocol):
    """Protocol for objects capable of returning monotonic timestamps."""

    def now(self) -> datetime:  # pragma: no cover - interface definition
        ...


class LiveClock:
    """Default wall-clock implementation."""

    def now(self) -> datetime:
        return datetime.now(tz=timezone.utc)


class ReplayClock:
    """Event-time clock advanced by the replayer.

    Work that a live session would delay with a sleep is scheduled here instead. It runs
    in time order, before the first recorded event that comes after it, so a replay gives
    the same result at any speed.
    """

    def __init__(self) -> None:
        self.started_at: datetime | None = None
        self._current: datetime | None = None
        self._pending: list[tuple[datetime, int, Action]] = []
        self._before_start: list[tuple[float, Action]] = []
        self._sequence = itertools.count()

    def now(self) -> datetime:
        """Return the event time, or the wall-clock time before the first event."""

        return self._current or datetime.now(tz=timezone.utc)

    def call_later(self, seconds: float, action: Action) -> None:
        """Run ``action`` after ``seconds`` of event time, counted from the first event."""

        if self._current is None:
            self._before_start.append((seconds, action))
            return
        due = self._current + timedelta(seconds=seconds)
        heapq.heappush(self._pending, (due, next(self._sequence), action))

    async def advance(self, ts: datetime) -> None:
        """Move to ``ts``, running everything that falls due on the way."""

        if self._current is None:
            self._current = self.started_at = ts
            waiting, self._before_start = self._before_start, []
            for seconds, action in waiting:
                self.call_later(seconds, action)
        while self._pending and self._pending[0][0] <= ts:
            due, _, action = heapq.heappop(self._pending)
            self._current = max(self._current, due)
            await action()
        self._current = max(self._current, ts)


__all__ = ["Clock", "LiveClock", "ReplayClock"]
