"""Order lifecycle shared by the L1 and L2 paper engines."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from itertools import chain
from typing import Any, ClassVar, Dict, List, Literal, Tuple

from core.clock import Action, Clock, LiveClock, ReplayClock
from core.config import Settings
from core.eventbus import EventBus
from core.types import (
    CancelRequest,
    EventType,
    Fill,
    MarketDataEvent,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)
from oms.risk import RiskManager
from simulator.book import OrderBook
from simulator.queue_model.tape import TapeQueue, traded_through
from simulator.rules import PaperRules

_EPS = 1e-12
# Codes stored with each trade: the side of the order that took liquidity.
_AGGRESSORS = {"B": OrderSide.BUY, "S": OrderSide.SELL}


@dataclass
class PaperEngine:
    """Validate, delay, match and cancel orders against a local book.

    Live sessions read orders from a bus queue and sleep for the configured latency.
    With a ``ReplayClock`` orders are handled inline and latency passes in event time.
    """

    source: ClassVar[str] = "paper"

    settings: Settings
    bus: EventBus
    rules: PaperRules
    symbol: str
    clock: Clock = field(default_factory=LiveClock)
    risk: RiskManager = field(init=False)
    book: OrderBook = field(init=False)
    _resting_orders: Dict[str, Order] = field(default_factory=dict, init=False)
    _stop_orders: Dict[str, Order] = field(default_factory=dict, init=False)
    _inflight_orders: Dict[str, Order] = field(default_factory=dict, init=False)
    _pending_cancels: set[str] = field(default_factory=set, init=False)
    _rested_at: Dict[str, datetime] = field(default_factory=dict, init=False)
    _tape_queue: TapeQueue | None = field(default=None, init=False)
    _last_event_ts: datetime | None = field(default=None, init=False)
    _last_trade_price: float | None = field(default=None, init=False)
    _events_processed: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        meta = self.settings.symbol_meta
        risk_cfg = self.rules.risk
        self.risk = RiskManager(
            lot_size=float(meta.get("lot_size", 0.0001)),
            tick_size=float(meta.get("tick_size", 0.01)),
            min_notional=float(meta.get("min_notional", 10.0)),
            max_inventory=float(risk_cfg.get("max_inventory", float("inf"))),
            min_notional_buffer=float(risk_cfg.get("min_notional_buffer", 1.0)),
            maker_fee_bps=self.rules.maker_fee_bps,
            taker_fee_bps=self.rules.taker_fee_bps,
            enforce_bands=bool(risk_cfg.get("enforce_bands", False)),
        )
        self.book = OrderBook(symbol=self.symbol)
        if self.rules.queue_model.lower() == "trades":
            self._tape_queue = TapeQueue()
        self._rng = random.Random(self.settings.app.global_seed)
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("order_cancel", self._on_cancel_request)
        if self._replaying:
            self.bus.subscribe("orders_in", self._on_order)
        else:
            self.bus.open_queue("orders_in")

    @property
    def _replaying(self) -> bool:
        return isinstance(self.clock, ReplayClock)

    async def run(self) -> None:
        """Consume orders until cancelled. In a replay, only prepare and return."""

        await self._prepare()
        if self._replaying:
            return
        async for order in self.bus.iter_queue("orders_in"):
            await self._on_order(order)

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    async def _prepare(self) -> None:
        """Load what the engine needs before its first order."""

    async def _when_ready(self, action: Action) -> None:
        """Run ``action`` once the book can be traded against."""

        await action()

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        raise NotImplementedError

    def _displayed_at(self, order: Order) -> float | None:
        """Return the market's quantity at the price of ``order``, or None if not visible."""

        raise NotImplementedError

    def _expires_orders(self) -> bool:
        """Tell whether the engine applies ``ttl_ms`` itself."""

        return True

    def _on_rested(self, order: Order, *, ts: datetime) -> None:
        """Called when an order joins the book."""

    def _on_reduced(self, order: Order, quantity: float, *, ts: datetime) -> None:
        """Called when an order trades against displayed liquidity."""

    def _on_closed(self, order: Order, *, ts: datetime) -> None:
        """Called when a resting order is filled or cancelled."""

    def _resting_liquidity(self) -> Literal["maker", "taker"]:
        return "maker"

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------
    async def _on_order(self, order: Order) -> None:
        if order.symbol == self.symbol:
            await self._handle_order(order)

    async def _handle_order(self, order: Order) -> None:
        await self._when_ready(partial(self._accept, order))

    async def _accept(self, order: Order) -> None:
        best_opp = self.book.best_ask() if order.side is OrderSide.BUY else self.book.best_bid()
        open_orders = chain(
            self._resting_orders.values(),
            self._stop_orders.values(),
            self._inflight_orders.values(),
        )
        try:
            price, quantity = self.risk.validate(
                side=order.side,
                order_type=order.type,
                price=order.price,
                quantity=order.quantity,
                reference_price=best_opp[0] if best_opp else None,
                open_quantity=sum(o.remaining for o in open_orders if o.side is order.side),
            )
        except ValueError:
            await self._reject(order)
            return

        if price is not None:
            order.price = price
        order.quantity = quantity

        if await self._cancelled_before_arrival(order):
            return
        if order.is_stop:
            order.trigger_side = order.trigger_side or self._default_trigger(order.side)
            self._stop_orders[order.order_id] = order
            return
        await self._activate_after_latency(order)

    async def _activate_after_latency(self, order: Order) -> None:
        self._inflight_orders[order.order_id] = order
        await self._after_latency(
            self.rules.latency_place_ms, partial(self._when_ready, partial(self._activate, order))
        )

    async def _activate(self, order: Order) -> None:
        self._inflight_orders.pop(order.order_id, None)
        if await self._cancelled_before_arrival(order):
            return
        order.mark_working(self.clock.now())
        await self._process_active_order(order)

    async def _process_active_order(self, order: Order) -> None:
        if order.type is OrderType.POST_ONLY and self._is_marketable(order, order.price):
            await self._reject(order)
            return

        limit_price = None if order.type is OrderType.MARKET else order.price
        if self._is_marketable(order, limit_price):
            available = self.book.total_available(order.side, limit_price)
            if order.tif == "FOK" and available < order.remaining - _EPS:
                await self._cancel_order(order)
                return
            taken = self.book.consume(order.side, order.remaining, limit_price=limit_price)
            if taken:
                await self._register_fills(order, taken, liquidity="taker")
            if order.remaining <= _EPS:
                return

        if order.type is OrderType.MARKET or order.tif in {"IOC", "FOK"}:
            await self._cancel_order(order)
            return
        ts = self.clock.now() if self._replaying else self._last_event_ts or self.clock.now()
        self._rest_order(order, ts=ts)
        await self.bus.publish("order_updates", order)

    def _rest_order(self, order: Order, *, ts: datetime) -> None:
        self._resting_orders[order.order_id] = order
        self._rested_at[order.order_id] = ts
        if self._tape_queue is not None:
            self._tape_queue.join(order, self._displayed_at(order))
        self._on_rested(order, ts=ts)

    def _forget(self, order_id: str) -> None:
        self._rested_at.pop(order_id, None)
        if self._tape_queue is not None:
            self._tape_queue.leave(order_id)

    def _is_marketable(self, order: Order, limit_price: float | None) -> bool:
        best_opp = self.book.best_ask() if order.side is OrderSide.BUY else self.book.best_bid()
        if best_opp is None:
            return False
        if limit_price is None:
            return True
        if order.side is OrderSide.BUY:
            return best_opp[0] <= limit_price + _EPS
        return best_opp[0] >= limit_price - _EPS

    # ------------------------------------------------------------------
    # Fills
    # ------------------------------------------------------------------
    async def _match_crossed_orders(self) -> None:
        """Fill resting orders that the market traded through, best price first.

        Each fill uses up displayed quantity, so it cannot fill another order as well.
        """

        orders = sorted(
            self._resting_orders.values(),
            key=lambda order: -order.price if order.side is OrderSide.BUY else order.price,
        )
        for order in orders:
            if order.order_id not in self._resting_orders:
                continue
            taken = self.book.consume(order.side, order.remaining, limit_price=order.price)
            quantity = sum(qty for _, qty in taken)
            if quantity > 0:
                await self._register_fills(
                    order, [(order.price, quantity)], liquidity=self._resting_liquidity()
                )

    async def _match_trade(self, event: MarketDataEvent) -> None:
        """Fill resting orders that a trade of the market reached.

        A trade at a worse price would have met our order first, whatever the queue model.
        """

        if not self._resting_orders or self._last_trade_price is None:
            return
        price = self._last_trade_price
        queue = self._tape_queue
        if queue is None:
            reached = [
                (order, order.remaining)
                for order in self._resting_orders.values()
                if traded_through(order, price)
            ]
        else:
            reached = queue.trade(
                self._resting_orders.values(),
                price=price,
                quantity=float(event.payload.get("quantity") or 0.0),  # type: ignore[arg-type]
                aggressor=_AGGRESSORS.get(str(event.payload.get("aggressor"))),
            )
        for order, quantity in reached:
            if order.order_id in self._resting_orders:  # A cancel can land during a fill.
                await self._register_fills(order, [(order.price, quantity)], liquidity="maker")

    def _observe_queues(self) -> None:
        if self._tape_queue is None:
            return
        for order in self._resting_orders.values():
            self._tape_queue.observe(order, self._displayed_at(order))

    async def _expire_orders(self, ts: datetime) -> None:
        if not self._expires_orders():
            return
        for order in list(self._resting_orders.values()):
            if order.ttl_ms is None or order.order_id not in self._resting_orders:
                continue
            expiry = self._rested_at[order.order_id] + timedelta(milliseconds=order.ttl_ms)
            if ts >= expiry:
                self._resting_orders.pop(order.order_id, None)
                await self._cancel_order(order)

    async def _register_fills(
        self,
        order: Order,
        fills: List[Tuple[float, float]],
        *,
        liquidity: Literal["maker", "taker"],
        from_queue: bool = False,
    ) -> None:
        ts = self.clock.now()
        for price, qty in fills:
            if qty <= 0:
                continue
            order.mark_filled(qty, ts)
            if order.status is OrderStatus.FILLED:
                # Before anything waits, so that a cancel can no longer reach the order.
                self._resting_orders.pop(order.order_id, None)
                self._forget(order.order_id)
            self.risk.apply_fill(side=order.side, quantity=qty)
            if not from_queue:
                self._on_reduced(order, qty, ts=ts)
            fill = Fill(
                order_id=order.order_id,
                symbol=order.symbol,
                venue=order.venue,
                side=order.side,
                price=price,
                quantity=qty,
                fee=self.risk.fee(price=price, quantity=qty, liquidity=liquidity),
                liquidity=liquidity,
                ts_event=ts,
                ts_ingest=ts,
                source=self.source,
                run_id=order.run_id,
            )
            await self.bus.publish("fills", fill)
        if order.status is OrderStatus.FILLED:
            self._on_closed(order, ts=ts)
        elif order.status is OrderStatus.CANCELLED:
            return  # Cancelled while the fill was being reported, and already announced.
        await self.bus.publish("order_updates", order)

    # ------------------------------------------------------------------
    # Cancels and rejections
    # ------------------------------------------------------------------
    async def _on_cancel_request(self, request: CancelRequest) -> None:
        order_id = request.order_id
        accepted = order_id in self._resting_orders or order_id in self._stop_orders
        await self._after_latency(
            self.rules.latency_cancel_ms, partial(self._cancel_by_id, order_id, accepted)
        )

    async def _cancel_by_id(self, order_id: str, accepted: bool) -> None:
        order = self._resting_orders.pop(order_id, None) or self._stop_orders.pop(order_id, None)
        if order is not None:
            await self._cancel_order(order)
        elif not accepted or order_id in self._inflight_orders:
            # The order has not reached the book yet. Cancel it when it does.
            self._pending_cancels.add(order_id)

    async def _cancelled_before_arrival(self, order: Order) -> bool:
        if order.order_id not in self._pending_cancels:
            return False
        self._pending_cancels.discard(order.order_id)
        await self._cancel_order(order)
        return True

    async def _cancel_order(self, order: Order, *, ts: datetime | None = None) -> None:
        ts = ts or self.clock.now()
        order.mark_cancelled(ts)
        self._forget(order.order_id)
        self._on_closed(order, ts=ts)
        await self.bus.publish("order_updates", order)

    async def _reject(self, order: Order) -> None:
        order.mark_rejected(self.clock.now())
        await self.bus.publish("order_updates", order)

    # ------------------------------------------------------------------
    # Stops
    # ------------------------------------------------------------------
    def _default_trigger(self, side: OrderSide) -> str:
        return (
            self.rules.trigger_buy_stop if side is OrderSide.BUY else self.rules.trigger_sell_stop
        )

    async def _evaluate_stop_orders(self, event_ts: datetime) -> None:
        if not self._stop_orders:
            return
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        prices = {
            "bid": best_bid[0] if best_bid else None,
            "ask": best_ask[0] if best_ask else None,
            "last": self._last_trade_price,
        }
        triggered: list[Order] = []
        for order in self._stop_orders.values():
            price = prices.get(order.trigger_side or self._default_trigger(order.side))
            if price is None or order.stop_price is None:
                continue
            if order.side is OrderSide.BUY and price >= order.stop_price - _EPS:
                triggered.append(order)
            elif order.side is OrderSide.SELL and price <= order.stop_price + _EPS:
                triggered.append(order)
        for order in triggered:
            if self._stop_orders.pop(order.order_id, None) is None:
                continue
            order.mark_triggered(event_ts)
            await self._activate_after_latency(order)

    def _record_event(self, event: MarketDataEvent) -> None:
        self._events_processed += 1
        self._last_event_ts = event.ts_event
        if event.type is EventType.TRADE:
            price: Any = event.payload.get("price")
            self._last_trade_price = float(price) if price is not None else None

    # ------------------------------------------------------------------
    # Latency
    # ------------------------------------------------------------------
    async def _after_latency(self, base_ms: int, action: Action) -> None:
        if isinstance(self.clock, ReplayClock):
            delay_ms = self._latency_ms(base_ms)
            if delay_ms > 0:
                self.clock.call_later(delay_ms / 1000, action)
                return
        else:
            await self._sleep_with_latency(base_ms)
        await action()

    def _latency_ms(self, base_ms: int) -> float:
        jitter = self.rules.latency_jitter_ms
        return max(0.0, base_ms + (self._rng.uniform(-jitter, jitter) if jitter > 0 else 0.0))

    async def _sleep_with_latency(self, base_ms: int) -> None:
        delay_ms = self._latency_ms(base_ms)
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000)


__all__ = ["PaperEngine"]
