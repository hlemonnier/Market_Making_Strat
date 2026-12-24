"""Feature extraction utilities (mid, volatility, microstructure inputs)."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import exp, log
from typing import Any, Deque, Iterable, List, Optional, Tuple

from core.types import EventType, MarketDataEvent


def _decay_constant(half_life: float, dt: float) -> float:
    if half_life <= 0 or dt <= 0:
        return 1.0
    return 1.0 - exp(-log(2.0) * dt / half_life)


class RollingWindow:
    """The latest samples of a series, with their values also kept in order.

    Every strategy step reads a median or a percentile of up to 10,000 samples, of which only
    a few are new.
    """

    def __init__(self, maxlen: int) -> None:
        self._maxlen = maxlen
        self._samples: Deque[Tuple[datetime, float]] = deque()
        self._ordered: List[float] = []

    def append(self, ts: datetime, value: float) -> None:
        if len(self._samples) == self._maxlen:
            self._drop_oldest()
        self._samples.append((ts, value))
        insort(self._ordered, value)

    def prune(self, horizon_seconds: float, now: datetime) -> None:
        horizon = timedelta(seconds=horizon_seconds)
        while self._samples and now - self._samples[0][0] > horizon:
            self._drop_oldest()

    def median(self) -> float:
        """Return the median, or 0 for an empty window."""

        count = len(self._ordered)
        if count == 0:
            return 0.0
        middle = count // 2
        if count % 2:
            return float(self._ordered[middle])
        return (self._ordered[middle - 1] + self._ordered[middle]) / 2

    def percentile(self, fraction: float) -> float:
        """Return the nearest-rank percentile, or 0 for an empty window."""

        if not self._ordered:
            return 0.0
        last = len(self._ordered) - 1
        return self._ordered[max(0, min(int(round(fraction * last)), last))]

    def _drop_oldest(self) -> None:
        _, value = self._samples.popleft()
        del self._ordered[bisect_left(self._ordered, value)]


@dataclass
class FeatureSnapshot:
    mid: float | None
    prev_mid: float | None
    bid: float | None
    ask: float | None
    bid_size: float | None
    ask_size: float | None
    spread: float | None
    sigma: float
    sigma_p50: float
    ofi_0p5: float
    imbalance: float | None
    depth_median_bid: float | None
    depth_median_ask: float | None
    mid_velocity: float | None
    ts: datetime | None
    mid_drift_px_0p2: float = 0.0
    mid_drift_ticks_0p2: float = 0.0
    ofi_abs_p95: float = 0.0


class FeatureExtractor:
    """Track microstructure features required by the V1.5 strategy."""

    def __init__(
        self,
        *,
        half_life_s: float,
        floor: float,
        ceil: float,
        tick_size: float,
        ofi_window_s: float = 0.5,
        depth_window_s: float = 300.0,
        velocity_window_s: float = 0.2,
        variance_dt_floor_s: float = 0.05,
    ) -> None:
        self._half_life = max(half_life_s, 1e-3)
        self._sigma_floor = floor
        self._sigma_ceil = ceil
        self._tick_size = max(tick_size, 1e-12)
        self._ofi_window = max(ofi_window_s, 0.1)
        self._depth_window = max(depth_window_s, 1.0)
        self._velocity_window = max(velocity_window_s, 0.05)
        self._variance_dt_floor = max(variance_dt_floor_s, 1e-6)

        self._last_mid_for_vol: float | None = None
        self._prev_mid_snapshot: float | None = None
        self._last_ts: datetime | None = None
        self._ewma_var: float = 0.0
        self._sigma_samples = RollingWindow(maxlen=3_600)

        self._best_bid: float | None = None
        self._best_bid_qty: float | None = None
        self._best_ask: float | None = None
        self._best_ask_qty: float | None = None

        self._mid_history: Deque[Tuple[datetime, float]] = deque(maxlen=10_000)
        self._ofi_events: Deque[Tuple[datetime, float]] = deque(maxlen=2_000)
        self._ofi_abs_samples = RollingWindow(maxlen=10_000)
        self._depth_samples_bid = RollingWindow(maxlen=3_600)
        self._depth_samples_ask = RollingWindow(maxlen=3_600)
        self._sigma_history_cache: Deque[float] = deque(maxlen=10_000)
        self._imbalance: float | None = None
        self._ofi_abs_window = max(self._ofi_window * 10.0, 30.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, event: MarketDataEvent) -> None:
        ts_event = event.ts_event or datetime.now(timezone.utc)
        self._ingest_event(event=event, ts_event=ts_event)
        mid = self.mid
        if mid is None:
            return

        if self._last_mid_for_vol is None or self._last_ts is None:
            self._last_mid_for_vol = mid
            self._prev_mid_snapshot = mid
            self._last_ts = ts_event
            sigma = self.sigma
            self._sigma_samples.append(ts_event, sigma)
            self._sigma_history_cache.append(sigma)
            self._mid_history.append((ts_event, mid))
            return

        dt = max((ts_event - self._last_ts).total_seconds(), 0.0)
        if dt <= 0:
            return
        alpha = _decay_constant(self._half_life, dt)
        prev_mid = max(self._last_mid_for_vol, 1e-12)
        try:
            log_ret = log(mid / prev_mid)
        except (ValueError, ZeroDivisionError):
            log_ret = 0.0
        dt_eff = max(dt, self._variance_dt_floor)
        sqrt_dt = dt_eff**0.5
        scaled = log_ret / sqrt_dt
        self._ewma_var = (1 - alpha) * self._ewma_var + alpha * scaled * scaled

        self._prev_mid_snapshot = self._last_mid_for_vol
        self._last_mid_for_vol = mid
        self._last_ts = ts_event

        sigma = self.sigma
        self._sigma_samples.append(ts_event, sigma)
        self._sigma_history_cache.append(sigma)

        self._mid_history.append((ts_event, mid))
        self._prune_time_series(self._mid_history, horizon_seconds=600.0, now=ts_event)

    @property
    def mid(self) -> Optional[float]:
        if self._best_bid is None or self._best_ask is None:
            return None
        return (self._best_bid + self._best_ask) / 2.0

    @property
    def sigma(self) -> float:
        sigma = self._ewma_var**0.5 if self._ewma_var > 0 else 0.0
        if sigma < self._sigma_floor:
            return self._sigma_floor
        if sigma > self._sigma_ceil:
            return self._sigma_ceil
        return sigma

    def sigma_history(self) -> list[float]:
        return list(self._sigma_history_cache)

    @property
    def sigma_last(self) -> float:
        return self.sigma

    def snapshot(self) -> FeatureSnapshot:
        now = self._last_ts
        bid = self._best_bid
        ask = self._best_ask
        spread = None
        if bid is not None and ask is not None:
            spread = max(ask - bid, 0.0)
        sigma_p50 = self._median(self._sigma_samples, 600.0, now)
        depth_median_bid = self._median(self._depth_samples_bid, self._depth_window, now)
        depth_median_ask = self._median(self._depth_samples_ask, self._depth_window, now)
        ofi_depth = self._ofi_depth(depth_median_bid + depth_median_ask)
        ofi = self._ofi_value(now, ofi_depth)
        velocity = self._mid_velocity(now)
        drift_px = self._mid_drift(now, horizon_s=0.2)
        drift_ticks = drift_px / self._tick_size if self._tick_size > 0 else 0.0
        ofi_abs_p95 = self._ofi_abs_percentile(now, 0.95, ofi_depth)
        return FeatureSnapshot(
            mid=self.mid,
            prev_mid=self._prev_mid_snapshot,
            bid=bid,
            ask=ask,
            bid_size=self._best_bid_qty,
            ask_size=self._best_ask_qty,
            spread=spread,
            sigma=self.sigma,
            sigma_p50=sigma_p50,
            ofi_0p5=ofi,
            imbalance=self._imbalance,
            depth_median_bid=depth_median_bid,
            depth_median_ask=depth_median_ask,
            mid_velocity=velocity,
            ts=now,
            mid_drift_px_0p2=drift_px,
            mid_drift_ticks_0p2=drift_ticks,
            ofi_abs_p95=ofi_abs_p95,
        )

    def mid_at(self, ts: datetime) -> float | None:
        """Return the first mid observed at or after ``ts`` if available."""
        if not self._mid_history:
            return None
        # Timestamps only increase and callers ask about recent ones, so start from the end.
        found = self._mid_history[-1][1]
        for entry_ts, mid in reversed(self._mid_history):
            if entry_ts < ts:
                break
            found = mid
        return found

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _ingest_event(self, *, event: MarketDataEvent, ts_event: datetime) -> None:
        if event.type is EventType.BOOK_TICKER:
            bid = self._extract_float(event.payload, "bid_price")
            ask = self._extract_float(event.payload, "ask_price")
            bid_qty = self._extract_float(event.payload, "bid_qty", fallback_key="bid_size")
            ask_qty = self._extract_float(event.payload, "ask_qty", fallback_key="ask_size")
            self._update_top_of_book(ts_event, bid, bid_qty, ask, ask_qty)
        elif event.type is EventType.DEPTH_SNAPSHOT:
            # Diffs list changed levels at any depth, so they say nothing about the best quote.
            bids = event.payload.get("bids")
            asks = event.payload.get("asks")
            bid = bid_qty = ask = ask_qty = None
            if isinstance(bids, Iterable):
                bid_entry = next(iter(bids), None)
                if isinstance(bid_entry, (list, tuple)) and len(bid_entry) >= 2:
                    bid = self._coerce_float(bid_entry[0])
                    bid_qty = self._coerce_float(bid_entry[1])
            if isinstance(asks, Iterable):
                ask_entry = next(iter(asks), None)
                if isinstance(ask_entry, (list, tuple)) and len(ask_entry) >= 2:
                    ask = self._coerce_float(ask_entry[0])
                    ask_qty = self._coerce_float(ask_entry[1])
            self._update_top_of_book(ts_event, bid, bid_qty, ask, ask_qty)

    def _update_top_of_book(
        self,
        ts: datetime,
        bid: float | None,
        bid_qty: float | None,
        ask: float | None,
        ask_qty: float | None,
    ) -> None:
        prev_bid = self._best_bid
        prev_bid_qty = self._best_bid_qty
        prev_ask = self._best_ask
        prev_ask_qty = self._best_ask_qty

        if bid is not None:
            self._best_bid = bid
        if bid_qty is not None:
            self._best_bid_qty = max(bid_qty, 0.0)
        if ask is not None:
            self._best_ask = ask
        if ask_qty is not None:
            self._best_ask_qty = max(ask_qty, 0.0)

        bid_contrib = self._ofi_bid(
            prev_price=prev_bid,
            prev_qty=prev_bid_qty,
            new_price=self._best_bid,
            new_qty=self._best_bid_qty,
        )
        ask_contrib = self._ofi_ask(
            prev_price=prev_ask,
            prev_qty=prev_ask_qty,
            new_price=self._best_ask,
            new_qty=self._best_ask_qty,
        )
        if bid_contrib or ask_contrib:
            self._ofi_events.append((ts, bid_contrib + ask_contrib))
            self._prune_time_series(self._ofi_events, self._ofi_window, ts)
            window_total = sum(value for _, value in self._ofi_events)
            self._ofi_abs_samples.append(ts, abs(window_total))
            self._ofi_abs_samples.prune(self._ofi_abs_window, ts)

        bid_qty_current = self._best_bid_qty or 0.0
        ask_qty_current = self._best_ask_qty or 0.0
        depth_total = bid_qty_current + ask_qty_current
        if depth_total > 0:
            self._imbalance = bid_qty_current / depth_total
        else:
            self._imbalance = None

        if bid_qty_current > 0:
            self._depth_samples_bid.append(ts, bid_qty_current)
            self._depth_samples_bid.prune(self._depth_window, ts)
        if ask_qty_current > 0:
            self._depth_samples_ask.append(ts, ask_qty_current)
            self._depth_samples_ask.prune(self._depth_window, ts)

    def _ofi_bid(
        self,
        *,
        prev_price: float | None,
        prev_qty: float | None,
        new_price: float | None,
        new_qty: float | None,
    ) -> float:
        if prev_price is None or prev_qty is None or new_price is None or new_qty is None:
            return 0.0
        if new_price > prev_price:
            return new_qty
        if new_price < prev_price:
            return -prev_qty
        return new_qty - prev_qty

    def _ofi_ask(
        self,
        *,
        prev_price: float | None,
        prev_qty: float | None,
        new_price: float | None,
        new_qty: float | None,
    ) -> float:
        if prev_price is None or prev_qty is None or new_price is None or new_qty is None:
            return 0.0
        if new_price < prev_price:
            return -new_qty
        if new_price > prev_price:
            return prev_qty
        return prev_qty - new_qty

    def _ofi_value(self, now: datetime | None, depth: float) -> float:
        if now is None:
            return 0.0
        self._prune_time_series(self._ofi_events, self._ofi_window, now)
        raw = sum(value for _, value in self._ofi_events)
        ofi = raw / depth
        if ofi > 1.0:
            return 1.0
        if ofi < -1.0:
            return -1.0
        return ofi

    def _ofi_depth(self, median_depth: float) -> float:
        """Typical displayed quantity at the best quotes, used to normalise OFI."""

        depth = median_depth
        if depth <= 0:
            depth = max((self._best_bid_qty or 0.0) + (self._best_ask_qty or 0.0), 1.0)
        return max(depth, 1e-9)

    def _mid_velocity(self, now: datetime | None) -> float | None:
        if now is None or not self._mid_history:
            return None
        target = now - timedelta(seconds=self._velocity_window)
        reference: Tuple[datetime, float] | None = None
        for entry_ts, entry_mid in reversed(self._mid_history):
            if entry_ts <= target:
                reference = (entry_ts, entry_mid)
                break
        if reference is None:
            reference = self._mid_history[0]
        latest_ts, latest_mid = self._mid_history[-1]
        dt = (latest_ts - reference[0]).total_seconds()
        if dt <= 0:
            return None
        return (latest_mid - reference[1]) / dt

    def _mid_drift(self, now: datetime | None, *, horizon_s: float) -> float:
        if now is None or not self._mid_history:
            return 0.0
        target = now - timedelta(seconds=horizon_s)
        reference_mid = None
        for entry_ts, entry_mid in reversed(self._mid_history):
            if entry_ts <= target:
                reference_mid = entry_mid
                break
        if reference_mid is None:
            reference_mid = self._mid_history[0][1]
        latest_mid = self._mid_history[-1][1]
        return latest_mid - reference_mid

    def _median(self, window: RollingWindow, horizon_s: float, now: datetime | None) -> float:
        if now is None:
            return 0.0
        window.prune(horizon_s, now)
        return window.median()

    def _ofi_abs_percentile(self, now: datetime | None, percentile: float, depth: float) -> float:
        if now is None:
            return 0.0
        self._ofi_abs_samples.prune(self._ofi_abs_window, now)
        return min(self._ofi_abs_samples.percentile(percentile) / depth, 1.0)

    def _prune_time_series(
        self,
        series: Deque[Tuple[datetime, float]],
        horizon_seconds: float,
        now: datetime,
    ) -> None:
        horizon = timedelta(seconds=horizon_seconds)
        while series and now - series[0][0] > horizon:
            series.popleft()

    def _extract_float(
        self, payload: dict[str, object], key: str, *, fallback_key: str | None = None
    ) -> float | None:
        value = payload.get(key)
        if value is None and fallback_key is not None:
            value = payload.get(fallback_key)
        return self._coerce_float(value)

    def _coerce_float(self, value: Any) -> float | None:
        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None


__all__ = ["FeatureExtractor", "FeatureSnapshot"]
