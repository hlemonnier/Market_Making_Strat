"""Exposure logging for passive quotes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import mean
from typing import Dict, List, Optional

from core.types import Order, OrderSide
from data.storage.repo import MarketDataRepository


@dataclass
class ExposureState:
    order: Order
    side: OrderSide
    ts_start: datetime
    delta_ticks: int
    fills_cnt: int = 0
    fills_qty: float = 0.0
    spread_accum: float = 0.0
    samples: int = 0
    ttf_ms: float | None = None


class ExposureLogger:
    """Accumulate quote exposures and persist them to Postgres."""

    def __init__(
        self,
        *,
        repo: Optional[MarketDataRepository],
        symbol: str,
        tick_size: float,
        run_id: str | None = None,
    ) -> None:
        self.repo = repo
        self.symbol = symbol
        self.tick_size = tick_size
        self._states: Dict[str, ExposureState] = {}
        self._run_id = run_id
        self._ttf_samples: Dict[int, List[float]] = defaultdict(list)

    def start(self, *, order: Order, delta_ticks: int, mid: float | None) -> None:
        ts = order.ts_created
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=datetime.now().astimezone().tzinfo)
        state = ExposureState(order=order, side=order.side, ts_start=ts, delta_ticks=delta_ticks)
        if mid is not None and self.tick_size > 0:
            if order.side is OrderSide.BUY:
                delta = max((mid - order.price) / self.tick_size, 0.0)
            else:
                delta = max((order.price - mid) / self.tick_size, 0.0)
            state.delta_ticks = max(int(delta), 0)
        if mid is not None:
            spread = abs(order.price - mid) * 2.0
            state.spread_accum = spread
            state.samples = 1
        self._states[order.order_id] = state

    def record_fill(self, *, order_id: str, quantity: float, ts: datetime | None = None) -> None:
        state = self._states.get(order_id)
        if state is None:
            return
        state.fills_cnt += 1
        state.fills_qty += quantity
        if state.ttf_ms is None:
            ts_event = ts or datetime.now(tz=timezone.utc)
            if state.ts_start.tzinfo is None:
                ts_start = state.ts_start.replace(tzinfo=timezone.utc)
            else:
                ts_start = state.ts_start
            delta_ms = max((ts_event - ts_start).total_seconds() * 1000.0, 0.0)
            state.ttf_ms = delta_ms
            self._ttf_samples[state.delta_ticks].append(delta_ms)

    def observe(self, *, order_id: str, mid: float | None) -> None:
        if mid is None:
            return
        state = self._states.get(order_id)
        if state is None:
            return
        spread = abs(state.order.price - mid) * 2.0
        state.spread_accum += spread
        state.samples += 1

    def discard(self, order_id: str) -> None:
        """Forget an order that never reached the book."""

        self._states.pop(order_id, None)

    async def stop(self, *, order_id: str, ts_end: datetime | None) -> None:
        state = self._states.pop(order_id, None)
        if state is None:
            return
        end_ts = ts_end or datetime.now(state.ts_start.tzinfo)
        time_exposed = max((end_ts - state.ts_start).total_seconds(), 0.0)
        spread_avg = None
        if state.samples > 0:
            spread_avg = state.spread_accum / state.samples
        payload = {
            "symbol": self.symbol,
            "side": state.side.name,
            "delta_ticks": state.delta_ticks,
            "ts_start": state.ts_start,
            "ts_end": end_ts,
            "time_exposed": time_exposed,
            "fills_cnt": state.fills_cnt,
            "fills_qty": state.fills_qty,
            "spread_avg": spread_avg,
            "ofi_avg": None,
            "imbalance_avg": None,
            "run_id": self._run_id,
        }
        if self.repo is not None:
            await self.repo.insert_exposure_batch([payload])

    async def flush(self, ts: datetime | None = None) -> None:
        now = ts or datetime.now(timezone.utc)
        for order_id in list(self._states.keys()):
            await self.stop(order_id=order_id, ts_end=now)

    def metrics_snapshot(self) -> dict[str, float]:
        data: dict[str, float] = {}
        for delta, samples in self._ttf_samples.items():
            if samples:
                data[str(delta)] = mean(samples)
        return data


__all__ = ["ExposureLogger"]
