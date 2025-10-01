"""Feature extraction utilities (mid, volatility, optional microstructure inputs)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, log
from typing import Optional

from core.types import EventType, MarketDataEvent


def _decay_constant(half_life: float, dt: float) -> float:
    if half_life <= 0 or dt <= 0:
        return 1.0
    return 1.0 - exp(-log(2.0) * dt / half_life)


@dataclass
class FeatureSnapshot:
    mid: float | None
    bid: float | None
    ask: float | None
    spread: float | None
    sigma: float
    ts: datetime | None


class FeatureExtractor:
    """Track mid price and EWMA volatility from inbound market data."""

    def __init__(
        self,
        *,
        half_life_s: float,
        floor: float,
        ceil: float,
    ) -> None:
        self._half_life = max(half_life_s, 1e-3)
        self._sigma_floor = floor
        self._sigma_ceil = ceil
        self._last_mid: float | None = None
        self._last_ts: datetime | None = None
        self._ewma_var: float = 0.0
        self._best_bid: float | None = None
        self._best_ask: float | None = None

    def update(self, event: MarketDataEvent) -> None:
        if event.type is EventType.BOOK_TICKER:
            bid = float(event.payload.get("bid_price", 0.0))
            ask = float(event.payload.get("ask_price", 0.0))
            if bid > 0:
                self._best_bid = bid
            if ask > 0:
                self._best_ask = ask
        elif event.type is EventType.DEPTH_SNAPSHOT:
            bids = event.payload.get("bids", [])
            asks = event.payload.get("asks", [])
            if bids:
                self._best_bid = float(bids[0][0])
            if asks:
                self._best_ask = float(asks[0][0])

        mid = self.mid
        if mid is None:
            return

        ts_event = event.ts_event or datetime.now(timezone.utc)
        if self._last_mid is None or self._last_ts is None:
            self._last_mid = mid
            self._last_ts = ts_event
            return

        dt = max((ts_event - self._last_ts).total_seconds(), 0.0)
        if dt <= 0:
            return
        alpha = _decay_constant(self._half_life, dt)
        change = (mid - self._last_mid) / max(self._last_mid, 1e-12)
        self._ewma_var = (1 - alpha) * self._ewma_var + alpha * change * change
        self._last_mid = mid
        self._last_ts = ts_event

    @property
    def mid(self) -> Optional[float]:
        if self._best_bid is None or self._best_ask is None:
            return None
        return (self._best_bid + self._best_ask) / 2.0

    @property
    def sigma(self) -> float:
        sigma = self._ewma_var ** 0.5 if self._ewma_var > 0 else 0.0
        if sigma < self._sigma_floor:
            return self._sigma_floor
        if sigma > self._sigma_ceil:
            return self._sigma_ceil
        return sigma

    def snapshot(self) -> FeatureSnapshot:
        mid = self.mid
        bid = self._best_bid
        ask = self._best_ask
        spread = None
        if bid is not None and ask is not None:
            spread = max(ask - bid, 0.0)
        return FeatureSnapshot(
            mid=mid,
            bid=bid,
            ask=ask,
            spread=spread,
            sigma=self.sigma,
            ts=self._last_ts,
        )


__all__ = ["FeatureExtractor", "FeatureSnapshot"]
