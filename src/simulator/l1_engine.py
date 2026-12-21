"""Level-1 paper matching engine."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

from core.config import Settings
from core.eventbus import EventBus
from core.types import (
    CancelRequest,
    EventType,
    Fill,
    MarketDataEvent,
    Order,
    OrderSide,
    OrderType,
)
from oms.fees import maker_fee, taker_fee
from simulator.book import OrderBook
from simulator.rules import PaperRules


@dataclass
class L1Engine:
    settings: Settings
    bus: EventBus
    rules: PaperRules
    symbol: str
    _resting_orders: dict[str, Order] = field(default_factory=dict, init=False)
    _stop_orders: dict[str, Order] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.book = OrderBook(symbol=self.symbol)
        # Allow running even if configuration requests L2 (used for testing/overrides).
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("order_cancel", self._on_cancel_request)
        self._pending_cancels: set[str] = set()
        self._events_processed = 0

    async def run(self) -> None:
        async for order in self.bus.iter_queue("orders_in"):
            if order.symbol != self.symbol:
                continue
            await self._handle_order(order)

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.symbol:
            return
        self._events_processed += 1
        if event.type is EventType.BOOK_TICKER:
            payload: Mapping[str, Any] = event.payload
            bid_price = float(payload.get("bid_price", 0.0))
            bid_qty = float(payload.get("bid_qty", 0.0))
            ask_price = float(payload.get("ask_price", 0.0))
            ask_qty = float(payload.get("ask_qty", 0.0))
            if bid_price > 0:
                self.book.update_bid(bid_price, bid_qty)
            if ask_price > 0:
                self.book.update_ask(ask_price, ask_qty)
            await self._match_resting_orders(event)
            await self._maybe_trigger_stops(event)

    async def _handle_order(self, order: Order) -> None:
        if order.is_stop:
            default_trigger = (
                self.rules.trigger_buy_stop
                if order.side is OrderSide.BUY
                else self.rules.trigger_sell_stop
            )
            order.trigger_side = order.trigger_side or default_trigger
            self._stop_orders[order.order_id] = order
            return
        if order.order_id in self._pending_cancels:
            self._pending_cancels.remove(order.order_id)
            order.mark_cancelled()
            await self.bus.publish("order_updates", order)
            return

        order.mark_working()
        filled = await self._try_fill(order)
        if not filled:
            self._resting_orders[order.order_id] = order
            await self.bus.publish("order_updates", order)

    async def _match_resting_orders(self, event: MarketDataEvent) -> None:
        for order_id in list(self._resting_orders.keys()):
            order = self._resting_orders[order_id]
            if await self._try_fill(order, event=event, resting=True):
                self._resting_orders.pop(order_id, None)

    async def _maybe_trigger_stops(self, event: MarketDataEvent) -> None:
        if not self._stop_orders:
            return
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        trigger_context = {
            "bid": best_bid[0] if best_bid else None,
            "ask": best_ask[0] if best_ask else None,
        }
        for order_id in list(self._stop_orders.keys()):
            order = self._stop_orders[order_id]
            trigger_side = order.trigger_side or (
                self.rules.trigger_buy_stop
                if order.side is OrderSide.BUY
                else self.rules.trigger_sell_stop
            )
            trigger_price = trigger_context.get(trigger_side)
            if trigger_price is None or order.stop_price is None:
                continue
            if order.side is OrderSide.BUY and trigger_price >= order.stop_price:
                await self._activate_stop(order, event)
            elif order.side is OrderSide.SELL and trigger_price <= order.stop_price:
                await self._activate_stop(order, event)

    async def _activate_stop(self, order: Order, event: MarketDataEvent) -> None:
        self._stop_orders.pop(order.order_id, None)
        order.mark_triggered(event.ts_event)
        filled = await self._try_fill(order, event=event)
        if not filled:
            self._resting_orders[order.order_id] = order
            await self.bus.publish("order_updates", order)

    async def _try_fill(
        self,
        order: Order,
        *,
        event: MarketDataEvent | None = None,
        resting: bool = False,
    ) -> bool:
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        now = event.ts_event if event else datetime.now(tz=timezone.utc)

        if order.side is OrderSide.BUY:
            if best_ask is None:
                return False
            fill_price = best_ask[0]
            if order.type is OrderType.LIMIT and fill_price > order.price + 1e-12:
                return False
        else:
            if best_bid is None:
                return False
            fill_price = best_bid[0]
            if order.type is OrderType.LIMIT and fill_price < order.price - 1e-12:
                return False

        fill_qty = order.remaining
        if fill_qty <= 0:
            return True

        order.mark_filled(fill_qty)
        latency = max(self.rules.latency_place_ms, 0)
        if latency:
            await asyncio.sleep(latency / 1000)

        notional = abs(fill_price * fill_qty)
        liquidity: Literal["maker", "taker"] = "taker"
        fee = taker_fee(notional, self.rules.taker_fee_bps)
        if resting and self.rules.maker_fill_ratio > 0.0:
            if random.random() < self.rules.maker_fill_ratio:
                liquidity = "maker"
                fee = maker_fee(notional, self.rules.maker_fee_bps)
        fill = Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            venue=order.venue,
            side=order.side,
            price=fill_price,
            quantity=fill_qty,
            fee=fee,
            liquidity=liquidity,
            ts_event=now,
            ts_ingest=datetime.now(tz=timezone.utc),
            source="paper_l1",
            run_id=order.run_id,
        )
        await self.bus.publish("fills", fill)
        await self.bus.publish("order_updates", order)
        return True

    async def _on_cancel_request(self, request: CancelRequest) -> None:
        order = self._resting_orders.pop(request.order_id, None)
        if order is None:
            self._pending_cancels.add(request.order_id)
            return
        order.mark_cancelled()
        await self.bus.publish("order_updates", order)

    def metrics_snapshot(self) -> dict[str, float | int | dict[str, object] | None]:
        return {
            "events_processed": self._events_processed,
            "resync_count": 0,
            "engine_dt_ms_mean": None,
            "hazard": {},
        }


__all__ = ["L1Engine"]
