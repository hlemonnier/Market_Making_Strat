"""Exposure logging for passive quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict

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


class ExposureLogger:
    """Accumulate quote exposures and persist them to Postgres."""

    def __init__(
        self,
        *,
        repo: MarketDataRepository,
        symbol: str,
        tick_size: float,
    ) -> None:
        self.repo = repo
        self.symbol = symbol
        self.tick_size = tick_size
        self._states: Dict[str, ExposureState] = {}

    def start(self, *, order: Order, delta_ticks: int, mid: float | None) -> None:
        ts = order.ts_created
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=datetime.now().astimezone().tzinfo)
        state = ExposureState(order=order, side=order.side, ts_start=ts, delta_ticks=delta_ticks)
        if mid is not None:
            spread = abs(order.price - mid) * 2.0
            state.spread_accum = spread
            state.samples = 1
        self._states[order.order_id] = state

    def record_fill(self, *, order_id: str, quantity: float) -> None:
        state = self._states.get(order_id)
        if state is None:
            return
        state.fills_cnt += 1
        state.fills_qty += quantity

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
        }
        await self.repo.insert_exposure_batch([payload])


__all__ = ["ExposureLogger"]
