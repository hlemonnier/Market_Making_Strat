"""Offline dataset construction for the hazard queue model."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterator, Mapping, Sequence

from core.config import Settings
from core.types import OrderSide
from data.storage.repo import MarketDataRepository
from replay.recorded_book import RecordedBook, float_ladder

EPS = 1e-9


@dataclass(slots=True)
class HazardSample:
    """Single observation for hazard calibration."""

    ts: datetime
    side: OrderSide
    delta_ticks: int
    size_label: str
    size_ratio: float
    order_size: float
    queue_ahead: float
    depth_level: float
    depth_side: float
    spread_ticks: float
    ofi: float
    imbalance: float
    sigma: float
    tod_sin: float
    tod_cos: float
    ttl_left: float
    delta_qty_total: float
    delta_qty_aggr: float
    delta_qty_cancel: float
    fill_ratios: dict[float, float]
    ttf: float
    window_s: float


@dataclass(slots=True)
class HazardDataset:
    """Collection of hazard samples with metadata."""

    samples: list[HazardSample]
    dt_ms: int
    horizons: tuple[float, ...]
    deltas: tuple[int, ...]
    size_labels: tuple[str, ...]

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self.samples)


class _LevelHistory:
    """Quantity of every price level over time, stored as changes only."""

    def __init__(self) -> None:
        self._changes: dict[int, tuple[list[int], list[float]]] = {}

    def record(self, level: int, step: int, quantity: float) -> None:
        steps, quantities = self._changes.setdefault(level, ([], []))
        if quantity != (quantities[-1] if quantities else 0.0):
            steps.append(step)
            quantities.append(quantity)

    def at(self, level: int, step: int) -> float:
        """Return the quantity shown at ``level`` during ``step``."""

        steps, quantities = self._changes.get(level, ([], []))
        index = bisect_right(steps, step)
        return quantities[index - 1] if index else 0.0

    def after(self, level: int, step: int) -> Iterator[tuple[int, float]]:
        """Yield the later changes of ``level`` as (step, quantity)."""

        steps, quantities = self._changes.get(level, ([], []))
        for index in range(bisect_right(steps, step), len(steps)):
            yield steps[index], quantities[index]


@dataclass
class _Segment:
    """Consecutive states of a book that stayed in sync."""

    states: list["_BookState"] = field(default_factory=list)
    bids: _LevelHistory = field(default_factory=_LevelHistory)
    asks: _LevelHistory = field(default_factory=_LevelHistory)


@dataclass
class _BookState:
    ts: datetime
    best_bid_idx: int | None
    best_bid_qty: float
    best_ask_idx: int | None
    best_ask_qty: float
    spread_ticks: float
    ofi: float
    imbalance: float
    sigma: float
    trades_bid: dict[int, float] = field(default_factory=dict)
    trades_ask: dict[int, float] = field(default_factory=dict)


class HazardDatasetBuilder:
    """Builds offline datasets for the hazard queue model from stored market data."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: MarketDataRepository,
        dt_ms: int,
        deltas: Sequence[int],
        size_profiles: Mapping[str, float],
        horizons: Sequence[float] = (1.0, 5.0),
        ttl_seconds: float = 2.0,
    ) -> None:
        if not deltas:
            raise ValueError("At least one delta must be provided")
        if not size_profiles:
            raise ValueError("Size profiles cannot be empty")

        self.settings = settings
        self.repo = repo
        self.dt_ms = int(dt_ms)
        self._dt = self.dt_ms / 1000.0
        self.deltas = tuple(sorted(set(int(d) for d in deltas)))
        self.size_profiles = {label: float(value) for label, value in size_profiles.items()}
        self.horizons = tuple(float(h) for h in horizons)
        self.ttl_seconds = float(ttl_seconds)

        symbol_meta = settings.symbol_meta or {}
        self.tick_size = float(symbol_meta.get("tick_size", 0.01))
        self.default_order_qty = float(symbol_meta.get("default_order_qty", 0.001))
        half_life = settings.paper.get("hazard", {}).get("ema_half_life_s", 30)
        self._sigma_alpha = self._compute_alpha(self._dt, half_life)

    @staticmethod
    def _compute_alpha(dt: float, half_life: float | None) -> float:
        if not half_life or half_life <= 0:
            return 1.0
        return 1.0 - math.exp(math.log(0.5) * dt / half_life)

    def _price_to_index(self, price: float) -> int:
        return int(round(price / self.tick_size))

    def _index_to_price(self, index: int) -> float:
        return index * self.tick_size

    async def build(self, symbol: str, *, start: datetime, end: datetime) -> HazardDataset:
        if end <= start:
            raise ValueError("End time must be after start time")

        recording = RecordedBook(repo=self.repo, symbol=symbol)
        in_sync = await recording.sync(start)

        depth_events = [
            row
            async for row in self.repo.iter_l2_diffs_from_u(
                symbol,
                recording.book.last_update_id or 0,
                # Every diff since the snapshot is needed to rebuild the book at the start.
                start_ts=None if in_sync else start - timedelta(seconds=1),
                end_ts=end,
            )
        ]
        trade_events = [
            row
            async for row in self.repo.iter_trades(
                symbol, start_ts=start - timedelta(seconds=1), end_ts=end
            )
        ]

        events: list[tuple[datetime, str, Mapping[str, Any]]] = []
        for row in depth_events:
            events.append((row["ts"], "diff", row))
        for row in trade_events:
            events.append((row["ts"], "trade", row))
        events.sort(key=lambda item: item[0])

        segments = await self._generate_segments(recording, events, start, end)
        samples = [sample for segment in segments for sample in self._build_samples(segment)]
        return HazardDataset(
            samples=samples,
            dt_ms=self.dt_ms,
            horizons=self.horizons,
            deltas=self.deltas,
            size_labels=tuple(self.size_profiles.keys()),
        )

    async def _generate_segments(
        self,
        recording: RecordedBook,
        events: Sequence[tuple[datetime, str, Mapping[str, Any]]],
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[_Segment]:
        segments: list[_Segment] = []
        segment: _Segment | None = None
        event_idx = 0
        trades_bid: defaultdict[int, float] = defaultdict(float)
        trades_ask: defaultdict[int, float] = defaultdict(float)
        prev_best_bid_qty = 0.0
        prev_best_ask_qty = 0.0
        prev_mid: float | None = None
        sigma_var = 0.0

        current_ts = start_ts
        while current_ts <= end_ts + timedelta(milliseconds=self.dt_ms):
            changed_bids: set[float] = set()
            changed_asks: set[float] = set()
            while event_idx < len(events) and events[event_idx][0] <= current_ts:
                _, kind, payload = events[event_idx]
                if kind == "diff":
                    if await recording.apply(payload) or not recording.in_sync:
                        segment = None  # Levels changed unseen. Start again from the snapshot.
                    changed_bids.update(px for px, _ in float_ladder(payload.get("bids", [])))
                    changed_asks.update(px for px, _ in float_ladder(payload.get("asks", [])))
                else:
                    price = float(payload["px"])
                    qty = float(payload["sz"])
                    aggressor = str(payload.get("aggressor"))
                    idx = self._price_to_index(price)
                    if aggressor.upper() == "B":
                        trades_ask[idx] += qty
                    elif aggressor.upper() == "S":
                        trades_bid[idx] += qty
                    else:
                        trades_ask[idx] += qty
                event_idx += 1

            book = recording.book
            if not recording.in_sync:
                trades_bid.clear()
                trades_ask.clear()
                current_ts += timedelta(milliseconds=self.dt_ms)
                continue
            if segment is None:
                segment = _Segment()
                segments.append(segment)
                changed_bids, changed_asks = set(book.bids), set(book.asks)
                prev_best_bid_qty = prev_best_ask_qty = 0.0
                prev_mid = None
                sigma_var = 0.0
            step = len(segment.states)
            for price in changed_bids:
                level = self._price_to_index(price)
                segment.bids.record(level, step, book.bids.get(price, 0.0))
            for price in changed_asks:
                level = self._price_to_index(price)
                segment.asks.record(level, step, book.asks.get(price, 0.0))

            best_bid = book.best_bid()
            best_ask = book.best_ask()
            best_bid_idx = self._price_to_index(best_bid[0]) if best_bid else None
            best_ask_idx = self._price_to_index(best_ask[0]) if best_ask else None
            best_bid_qty = best_bid[1] if best_bid else 0.0
            best_ask_qty = best_ask[1] if best_ask else 0.0
            spread_ticks = float(
                (best_ask_idx - best_bid_idx)
                if best_bid_idx is not None and best_ask_idx is not None
                else 0.0
            )

            ofi = (best_bid_qty - prev_best_bid_qty) - (best_ask_qty - prev_best_ask_qty)
            prev_best_bid_qty = best_bid_qty
            prev_best_ask_qty = best_ask_qty

            mid = None
            if best_bid_idx is not None and best_ask_idx is not None:
                bid_price = self._index_to_price(best_bid_idx)
                ask_price = self._index_to_price(best_ask_idx)
                mid = 0.5 * (bid_price + ask_price)
            if mid is not None and prev_mid is not None and prev_mid > 0:
                # Per square-root second, with the same dt floor as the queue model.
                variance = ((mid - prev_mid) / prev_mid) ** 2 / max(self._dt, 0.05)
                sigma_var = (1 - self._sigma_alpha) * sigma_var + self._sigma_alpha * variance
            sigma = math.sqrt(max(sigma_var, 0.0))
            prev_mid = mid if mid is not None else prev_mid

            imbalance = 0.0
            if best_bid_qty + best_ask_qty > 0:
                imbalance = best_bid_qty / (best_bid_qty + best_ask_qty)

            state = _BookState(
                ts=current_ts,
                best_bid_idx=best_bid_idx,
                best_bid_qty=best_bid_qty,
                best_ask_idx=best_ask_idx,
                best_ask_qty=best_ask_qty,
                spread_ticks=spread_ticks,
                ofi=ofi,
                imbalance=imbalance,
                sigma=sigma,
                trades_bid=dict(trades_bid),
                trades_ask=dict(trades_ask),
            )
            segment.states.append(state)

            trades_bid = defaultdict(float)
            trades_ask = defaultdict(float)
            current_ts += timedelta(milliseconds=self.dt_ms)

        return segments

    def _build_samples(self, segment: _Segment) -> list[HazardSample]:
        states = segment.states
        if len(states) < 2:
            return []
        samples: list[HazardSample] = []
        window_s = self._dt

        for i in range(len(states) - 1):
            state = states[i]
            next_state = states[i + 1]
            if state.best_bid_idx is None or state.best_ask_idx is None:
                continue
            tod_angle = 2 * math.pi * (state.ts.hour + state.ts.minute / 60.0) / 24.0
            tod_sin = math.sin(tod_angle)
            tod_cos = math.cos(tod_angle)

            for side in (OrderSide.BUY, OrderSide.SELL):
                levels = segment.bids if side is OrderSide.BUY else segment.asks
                best_idx = state.best_bid_idx if side is OrderSide.BUY else state.best_ask_idx
                if best_idx is None:
                    continue

                for delta in self.deltas:
                    level_idx = best_idx - delta if side is OrderSide.BUY else best_idx + delta
                    depth_level = levels.at(level_idx, i)
                    if depth_level <= 0:
                        continue
                    first, last = sorted((best_idx, level_idx))
                    depth_side = sum(levels.at(level, i) for level in range(first, last + 1))
                    queue_ahead = depth_level
                    next_qty = levels.at(level_idx, i + 1)
                    delta_qty = max(queue_ahead - next_qty, 0.0)
                    trade_map = (
                        next_state.trades_bid if side is OrderSide.BUY else next_state.trades_ask
                    )
                    trade_qty = min(trade_map.get(level_idx, 0.0), delta_qty)
                    cancel_qty = max(delta_qty - trade_qty, 0.0)

                    for label, ratio in self.size_profiles.items():
                        order_size = max(self.default_order_qty * ratio, depth_level * ratio, EPS)
                        fill_ratios, ttf = self._future_metrics(
                            states,
                            levels,
                            i,
                            level_idx,
                            queue_ahead,
                            order_size,
                        )
                        sample = HazardSample(
                            ts=state.ts,
                            side=side,
                            delta_ticks=delta,
                            size_label=label,
                            size_ratio=ratio,
                            order_size=order_size,
                            queue_ahead=queue_ahead,
                            depth_level=depth_level,
                            depth_side=depth_side,
                            spread_ticks=max(state.spread_ticks, EPS),
                            ofi=state.ofi,
                            imbalance=state.imbalance,
                            sigma=state.sigma,
                            tod_sin=tod_sin,
                            tod_cos=tod_cos,
                            ttl_left=self.ttl_seconds,
                            delta_qty_total=delta_qty,
                            delta_qty_aggr=trade_qty,
                            delta_qty_cancel=cancel_qty,
                            fill_ratios=fill_ratios,
                            ttf=ttf,
                            window_s=window_s,
                        )
                        samples.append(sample)

        return samples

    def _future_metrics(
        self,
        states: Sequence[_BookState],
        levels: _LevelHistory,
        start_index: int,
        level_idx: int,
        queue_ahead: float,
        order_size: float,
    ) -> tuple[dict[float, float], float]:
        remaining_queue = queue_ahead
        remaining_order = order_size
        fills_by_horizon = {h: 0.0 for h in self.horizons}
        ttf = math.inf
        base_ts = states[start_index].ts

        prev_qty = levels.at(level_idx, start_index)
        for j, curr_qty in levels.after(level_idx, start_index):
            delta_qty = max(prev_qty - curr_qty, 0.0)
            prev_qty = curr_qty

            consumed_queue = min(delta_qty, remaining_queue)
            remaining_queue -= consumed_queue
            available_for_order = max(delta_qty - consumed_queue, 0.0)
            fill_qty = min(available_for_order, remaining_order)
            remaining_order -= fill_qty

            elapsed = (states[j].ts - base_ts).total_seconds()
            for horizon in self.horizons:
                if elapsed <= horizon:
                    fills_by_horizon[horizon] += fill_qty

            if remaining_queue <= EPS and ttf is math.inf:
                ttf = elapsed
            if remaining_order <= EPS:
                break

        ratios = {
            horizon: min(1.0, fills / max(order_size, EPS))
            for horizon, fills in fills_by_horizon.items()
        }
        return ratios, ttf


__all__ = [
    "HazardDataset",
    "HazardDatasetBuilder",
    "HazardSample",
]
