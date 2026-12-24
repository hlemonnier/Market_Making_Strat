"""Volatility of a price that is quoted at irregular times."""

from __future__ import annotations

import math
from datetime import datetime


class SampledVolatility:
    """Exponentially weighted volatility per square root of a second.

    Returns are measured over at least ``interval_s``. Quote by quote they are misleading: on
    BTCUSDC most quotes come within 50 ms of each other and moves continue across them, so
    their variance misses more than half of the volatility of one-second returns.
    """

    def __init__(self, *, half_life_s: float, interval_s: float = 1.0) -> None:
        self._half_life = max(half_life_s, 1e-3)
        self._interval = max(interval_s, 1e-3)
        self._ts: datetime | None = None
        self._price = 0.0
        self._sum = 0.0
        self._weight = 0.0

    def update(self, ts: datetime, price: float) -> None:
        if price <= 0:
            return
        if self._ts is None:
            self._ts, self._price = ts, price
            return
        dt = (ts - self._ts).total_seconds()
        if dt < self._interval:
            return
        keep = 0.5 ** (dt / self._half_life)
        self._sum = keep * self._sum + (1 - keep) * math.log(price / self._price) ** 2 / dt
        self._weight = keep * self._weight + (1 - keep)
        self._ts, self._price = ts, price

    @property
    def value(self) -> float:
        """Return the estimate, or 0 before the first full interval."""

        # Dividing by the weight stops the first minutes from being biased towards 0.
        return math.sqrt(self._sum / self._weight) if self._weight > 0 else 0.0


__all__ = ["SampledVolatility"]
