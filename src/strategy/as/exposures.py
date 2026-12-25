"""Exposure logging for passive quotes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Dict, List, Optional

from core.types import Order, OrderSide
from data.storage.repo import MarketDataRepository


@dataclass
class ExposureState:
    order: Order
    delta_ticks: int
    spread_accum: float
    samples: int = 1
    fills_cnt: int = 0
    fills_qty: float = 0.0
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

    def start(self, *, order: Order, mid: float) -> None:
        distance = mid - order.price if order.side is OrderSide.BUY else order.price - mid
        self._states[order.order_id] = ExposureState(
            order=order,
            delta_ticks=max(int(distance / self.tick_size), 0),
            spread_accum=abs(distance) * 2.0,
        )

    def record_fill(self, *, order_id: str, quantity: float, ts: datetime) -> None:
        state = self._states.get(order_id)
        if state is None:
            return
        state.fills_cnt += 1
        state.fills_qty += quantity
        if state.ttf_ms is None:
            state.ttf_ms = max((ts - state.order.ts_created).total_seconds() * 1000.0, 0.0)
            self._ttf_samples[state.delta_ticks].append(state.ttf_ms)

    def observe(self, *, order_id: str, mid: float) -> None:
        state = self._states.get(order_id)
        if state is None:
            return
        state.spread_accum += abs(state.order.price - mid) * 2.0
        state.samples += 1

    def discard(self, order_id: str) -> None:
        """Forget an order that never reached the book."""

        self._states.pop(order_id, None)

    async def stop(self, *, order_id: str, ts_end: datetime) -> None:
        state = self._states.pop(order_id, None)
        if state is None:
            return
        ts_start = state.order.ts_created
        payload = {
            "symbol": self.symbol,
            "side": state.order.side.name,
            "delta_ticks": state.delta_ticks,
            "ts_start": ts_start,
            "ts_end": ts_end,
            "time_exposed": max((ts_end - ts_start).total_seconds(), 0.0),
            "fills_cnt": state.fills_cnt,
            "fills_qty": state.fills_qty,
            "spread_avg": state.spread_accum / state.samples,
            "run_id": self._run_id,
        }
        if self.repo is not None:
            await self.repo.insert_exposure_batch([payload])

    async def flush(self, ts: datetime) -> None:
        for order_id in list(self._states):
            await self.stop(order_id=order_id, ts_end=ts)

    def metrics_snapshot(self) -> dict[str, float]:
        return {str(delta): mean(samples) for delta, samples in self._ttf_samples.items()}


__all__ = ["ExposureLogger"]
