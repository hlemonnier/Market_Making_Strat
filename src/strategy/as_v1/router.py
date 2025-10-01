"""Order routing helpers: place/cancel with TTL, dedupe, anti-flap."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional

from core.eventbus import EventBus
from core.types import CancelRequest, Order, OrderSide, OrderStatus, OrderType
from oms.orders import OrderManager

from .quoting import QuoteCandidate


@dataclass
class ActiveQuote:
    order: Order
    price: float
    quantity: float
    ts_created: datetime
    delta_ticks: int


class QuoteRouter:
    """Maintain a pair of quotes, handle replacements and TTL/cancels."""

    def __init__(
        self,
        *,
        bus: EventBus,
        order_manager: OrderManager,
        ttl_ms: float,
        maker_tif: str,
        tick_size: float,
        exposures,
        inventory_manager,
        replace_threshold_ticks: int = 1,
    ) -> None:
        self.bus = bus
        self.order_manager = order_manager
        self.ttl_ms = ttl_ms
        self.maker_tif = maker_tif
        self.tick_size = tick_size
        self.replace_threshold_ticks = max(replace_threshold_ticks, 1)
        self._active: Dict[OrderSide, ActiveQuote] = {}
        self._exposures = exposures
        self._inventory = inventory_manager

    async def on_order_update(self, order: Order) -> None:
        state = self._active.get(order.side)
        if state and state.order.order_id == order.order_id:
            state.order = order
            if order.status in {OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED}:
                ts = datetime.now(timezone.utc)
                await self._exposures.stop(order_id=order.order_id, ts_end=ts)
                if order.status is OrderStatus.CANCELLED:
                    self._inventory.record_cancel(ts)
                self._active.pop(order.side, None)

    async def on_cancel(self, order_id: str) -> None:
        for side, state in list(self._active.items()):
            if state.order.order_id == order_id:
                self._active.pop(side, None)

    async def process(
        self,
        *,
        quotes: Iterable[QuoteCandidate],
        now: datetime,
        mid: float | None,
    ) -> None:
        desired: Dict[OrderSide, QuoteCandidate] = {q.side: q for q in quotes}
        for side in (OrderSide.BUY, OrderSide.SELL):
            candidate = desired.get(side)
            state = self._active.get(side)
            if candidate is None:
                if state is not None:
                    await self._cancel(state, reason="inventory_gate")
                continue
            if state is None:
                await self._submit(candidate, now, mid)
                continue
            if self._needs_replace(state, candidate, now):
                await self._cancel(state, reason="quote_refresh")
                await self._submit(candidate, now, mid)

    def _needs_replace(self, state: ActiveQuote, candidate: QuoteCandidate, now: datetime) -> bool:
        price_diff = abs(state.price - candidate.price)
        tick_threshold = self.replace_threshold_ticks * self.tick_size
        if price_diff > tick_threshold + 1e-12:
            return True
        if abs(state.quantity - candidate.quantity) > 1e-12:
            return True
        elapsed_ms = (now - state.ts_created).total_seconds() * 1000.0
        if elapsed_ms >= self.ttl_ms:
            return True
        return False

    async def _submit(self, candidate: QuoteCandidate, now: datetime, mid: float | None) -> None:
        order = self.order_manager.create(
            side=candidate.side,
            quantity=candidate.quantity,
            price=candidate.price,
            order_type=OrderType.LIMIT,
            tif=self.maker_tif,
        )
        order.ttl_ms = self.ttl_ms
        state = ActiveQuote(order=order, price=candidate.price, quantity=candidate.quantity, ts_created=now, delta_ticks=candidate.delta_ticks)
        self._active[candidate.side] = state
        self._exposures.start(order=order, delta_ticks=candidate.delta_ticks, mid=mid)
        await self.bus.publish("orders_in", order)

    async def _cancel(self, state: ActiveQuote, *, reason: str) -> None:
        ts = datetime.now(timezone.utc)
        await self.bus.publish("order_cancel", CancelRequest(order_id=state.order.order_id, reason=reason, ts=ts))
        await self._exposures.stop(order_id=state.order.order_id, ts_end=ts)
        self._inventory.record_cancel(ts)
        self._active.pop(state.order.side, None)

    def active_quote(self, side: OrderSide) -> Optional[ActiveQuote]:
        return self._active.get(side)


__all__ = ["QuoteRouter", "ActiveQuote"]
