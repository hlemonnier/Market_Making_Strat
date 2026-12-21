"""Level-2 paper trading engine with walk-the-book, latency, and hazard queue."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Mapping, Tuple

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
from data.binance.rest import BinanceRestClient
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence
from oms.risk import RiskManager
from simulator.book import OrderBook, OrderBookOutOfSync
from simulator.queue_model.hazard import HazardCancelEvent, HazardFillEvent, HazardQueueModel
from simulator.rules import PaperRules


@dataclass
class L2Engine:
    settings: Settings
    bus: EventBus
    rules: PaperRules
    symbol: str
    risk: RiskManager = field(init=False)
    book: OrderBook = field(init=False)
    _resting_orders: Dict[str, Order] = field(default_factory=dict, init=False)
    _stop_orders: Dict[str, Order] = field(default_factory=dict, init=False)
    _depth_ready: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _resync_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _queue_model: HazardQueueModel | None = field(default=None, init=False)
    _last_event_ts: datetime | None = field(default=None, init=False)
    _hazard_loaded: bool = field(default=False, init=False)
    _queue_dt_seconds: float = field(default=0.0, init=False)
    _queue_config: Dict[str, object] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.rules.fill_mode.upper() != "L2":
            raise ValueError("L2 engine expects fill_mode L2")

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
        self._queue_dt_seconds = max(self.rules.dt_ms, 1) / 1000.0
        if self.rules.queue_model.lower() == "hazard":
            self._queue_config = dict(self.rules.hazard or {})
            hazard_cfg = dict(self._queue_config)
            self._queue_model = HazardQueueModel(
                symbol=self.symbol,
                tick_size=float(meta.get("tick_size", 0.01)),
                lot_size=float(meta.get("lot_size", 0.0001)),
                dt_seconds=self._queue_dt_seconds,
                config=hazard_cfg,
            )
        else:
            self._hazard_loaded = True
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("order_cancel", self._on_cancel_request)
        self._pending_cancels: set[str] = set()
        self._events_processed = 0
        self._resync_count = 0

    async def run(self) -> None:
        await self._ensure_book_ready()
        async for order in self.bus.iter_queue("orders_in"):
            if order.symbol != self.symbol:
                continue
            await self._handle_order(order)

    async def _handle_order(self, order: Order) -> None:
        await self._ensure_book_ready()

        best_opp = self.book.best_ask() if order.side is OrderSide.BUY else self.book.best_bid()
        reference_price = best_opp[0] if best_opp else None

        try:
            price, quantity = self.risk.validate(
                side=order.side,
                order_type=order.type,
                price=order.price,
                quantity=order.quantity,
                reference_price=reference_price,
            )
        except ValueError:
            order.mark_rejected()
            await self.bus.publish("order_updates", order)
            return

        if price is not None:
            order.price = price
        order.quantity = quantity

        if order.is_stop:
            trigger_default = (
                self.rules.trigger_buy_stop
                if order.side is OrderSide.BUY
                else self.rules.trigger_sell_stop
            )
            order.trigger_side = order.trigger_side or trigger_default
            self._stop_orders[order.order_id] = order
            return

        if order.order_id in self._pending_cancels:
            self._pending_cancels.discard(order.order_id)
            order.mark_cancelled()
            await self.bus.publish("order_updates", order)
            return

        await self._sleep_with_latency(self.rules.latency_place_ms)
        order.mark_working()

        await self._process_active_order(order)

    async def _process_active_order(self, order: Order) -> None:
        aggressive_fills = []
        limit_price = order.price if order.type is OrderType.LIMIT else None
        is_marketable = self._is_marketable(order, limit_price)

        if order.type is OrderType.MARKET or is_marketable:
            aggressive_fills = self.book.consume(
                order.side, order.remaining, limit_price=limit_price
            )
            filled_qty = sum(qty for _, qty in aggressive_fills)

            if order.tif == "FOK" and filled_qty < order.remaining - 1e-12:
                order.mark_cancelled()
                await self.bus.publish("order_updates", order)
                return

            if aggressive_fills:
                await self._register_fills(order, aggressive_fills, liquidity="taker")

            if order.remaining <= 1e-12:
                return

            if order.tif == "IOC":
                order.mark_cancelled()
                await self.bus.publish("order_updates", order)
                return

        if order.tif != "IOC" and order.remaining > 1e-12:
            ts = self._last_event_ts or datetime.now(tz=timezone.utc)
            self._rest_order(order, ts=ts)
            await self.bus.publish("order_updates", order)

    def _rest_order(self, order: Order, *, ts: datetime) -> None:
        self._resting_orders[order.order_id] = order
        if self._queue_model is not None:
            self._queue_model.add_order(order, book=self.book, ts=ts)

    async def _register_fills(
        self,
        order: Order,
        fills: List[Tuple[float, float]],
        *,
        liquidity: Literal["maker", "taker"],
    ) -> None:
        last_fill_ts: datetime | None = None
        for price, qty in fills:
            if qty <= 0:
                continue
            order.mark_filled(qty)
            fee = self.risk.fee(price=price, quantity=qty, liquidity=liquidity)
            fill = Fill(
                order_id=order.order_id,
                symbol=order.symbol,
                venue=order.venue,
                side=order.side,
                price=price,
                quantity=qty,
                fee=fee,
                liquidity=liquidity,
                ts_event=datetime.now(tz=timezone.utc),
                ts_ingest=datetime.now(tz=timezone.utc),
                source="paper_l2",
                run_id=order.run_id,
            )
            last_fill_ts = fill.ts_event
            self.risk.apply_fill(side=order.side, quantity=qty)
            if self._queue_model is not None and liquidity == "taker":
                self._queue_model.handle_external_fill(order.order_id, qty)
            await self.bus.publish("fills", fill)
        await self.bus.publish("order_updates", order)
        if order.status is OrderStatus.FILLED:
            self._resting_orders.pop(order.order_id, None)
            if self._queue_model is not None:
                self._queue_model.remove(order.order_id, ts=last_fill_ts, outcome="filled")

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.symbol:
            return
        self._events_processed += 1
        self._last_event_ts = event.ts_event
        if event.type is EventType.DEPTH_UPDATE:
            payload: Mapping[str, Any] = event.payload
            update = {
                "first_update_id": int(payload["first_update_id"]),
                "final_update_id": int(payload["final_update_id"]),
                "bids": [tuple(level) for level in payload.get("bids", [])],
                "asks": [tuple(level) for level in payload.get("asks", [])],
            }
            try:
                self.book.buffer_depth_update(update)
            except OrderBookOutOfSync:
                await self._resync_book(force=True)
                return
            if self.book.last_update_id is not None:
                self._depth_ready.set()
                await self._match_resting_orders(event_ts=event.ts_event)
                await self._evaluate_stop_orders(event.ts_event)
        elif event.type is EventType.BOOK_TICKER:
            if self.book.last_update_id is not None:
                self._depth_ready.set()
                if self._queue_model is not None:
                    self._queue_model.advance(ts=event.ts_event, book=self.book)
                await self._evaluate_stop_orders(event.ts_event)

    async def _match_resting_orders(self, *, event_ts: datetime) -> None:
        if not self._resting_orders:
            return
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        tol = 1e-12
        for order_id in list(self._resting_orders.keys()):
            order = self._resting_orders.get(order_id)
            if order is None:
                continue
            best_opp = best_ask if order.side is OrderSide.BUY else best_bid
            if best_opp is None:
                continue
            opp_price, opp_qty = best_opp
            limit_price = order.price
            if self._queue_model is None:
                if limit_price is not None:
                    if order.side is OrderSide.BUY and opp_price > limit_price + tol:
                        continue
                    if order.side is OrderSide.SELL and opp_price < limit_price - tol:
                        continue
                qty = min(order.remaining, opp_qty)
                if qty <= 0:
                    continue
                price = limit_price if limit_price is not None else opp_price
                await self._register_fills(order, [(price, qty)], liquidity="maker")
                continue
            if limit_price is None:
                continue
            crossed = False
            if order.side is OrderSide.BUY:
                crossed = opp_price <= limit_price + tol
            else:
                crossed = opp_price >= limit_price - tol
            if crossed:
                qty = min(order.remaining, opp_qty)
                if qty > 0:
                    price = limit_price if limit_price is not None else opp_price
                    await self._register_fills(order, [(price, qty)], liquidity="maker")
        if self._queue_model is None:
            return
        actions = self._queue_model.advance(ts=event_ts, book=self.book)
        for action in actions:
            if isinstance(action, HazardFillEvent):
                order = self._resting_orders.get(action.order_id)
                if order is None:
                    continue
                await self._register_fills(
                    order, [(action.price, action.quantity)], liquidity="maker"
                )
            elif isinstance(action, HazardCancelEvent):
                order = self._resting_orders.get(action.order_id)
                if order is None:
                    continue
                order.mark_cancelled()
                self._resting_orders.pop(order.order_id, None)
                self._queue_model.remove(order.order_id, ts=action.ts_event, outcome="cancelled")
                await self.bus.publish("order_updates", order)

    async def _on_cancel_request(self, request: CancelRequest) -> None:
        order_id = request.order_id
        order = self._resting_orders.get(order_id)
        if order is None:
            self._pending_cancels.add(order_id)
            return
        await self._sleep_with_latency(self.rules.latency_cancel_ms)
        if order_id not in self._resting_orders:
            return
        order.mark_cancelled()
        self._resting_orders.pop(order.order_id, None)
        if self._queue_model is not None:
            self._queue_model.remove(
                order.order_id, ts=datetime.now(tz=timezone.utc), outcome="cancelled"
            )
        await self.bus.publish("order_updates", order)

    async def _evaluate_stop_orders(self, event_ts: datetime) -> None:
        if not self._stop_orders:
            return
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        last_price = None
        if best_bid and best_ask:
            last_price = (best_bid[0] + best_ask[0]) / 2
        triggered: list[Order] = []
        for order_id, order in list(self._stop_orders.items()):
            trigger_side = order.trigger_side or (
                self.rules.trigger_buy_stop
                if order.side is OrderSide.BUY
                else self.rules.trigger_sell_stop
            )
            compare_price = None
            if trigger_side == "ask":
                compare_price = best_ask[0] if best_ask else None
            elif trigger_side == "bid":
                compare_price = best_bid[0] if best_bid else None
            elif trigger_side == "last":
                compare_price = last_price
            if compare_price is None or order.stop_price is None:
                continue
            tol = 1e-12
            if order.side is OrderSide.BUY and compare_price >= order.stop_price - tol:
                triggered.append(order)
            elif order.side is OrderSide.SELL and compare_price <= order.stop_price + tol:
                triggered.append(order)
        for order in triggered:
            await self._trigger_stop_order(order, event_ts=event_ts)

    async def _trigger_stop_order(self, order: Order, *, event_ts: datetime) -> None:
        if order.order_id in self._stop_orders:
            self._stop_orders.pop(order.order_id, None)
        order.mark_triggered(event_ts)
        await self._sleep_with_latency(self.rules.latency_place_ms)
        await self._process_active_order(order)

    async def _ensure_book_ready(self) -> None:
        await self._ensure_queue_model()
        if self.book.last_update_id is None:
            await self._resync_book(force=True)
        await self._depth_ready.wait()

    async def _resync_book(self, *, force: bool = False) -> None:
        async with self._resync_lock:
            if self.book.last_update_id is not None and not force:
                return
            self._depth_ready.clear()
            rest_cfg = self.settings.venue_config.get("rest", {})
            depth_cfg = rest_cfg.get("depth_snapshot", {})
            limit = int(depth_cfg.get("limit", 5000))
            client = BinanceRestClient(settings=self.settings, symbol=self.symbol)
            try:
                snapshot = await client.get_depth_snapshot(limit=limit)
            finally:
                await client.close()
            last_update_id = int(snapshot["lastUpdateId"])
            bids = [(float(price), float(qty)) for price, qty in snapshot.get("bids", [])]
            asks = [(float(price), float(qty)) for price, qty in snapshot.get("asks", [])]
            self.book.apply_snapshot(bids=bids, asks=asks, last_update_id=last_update_id)
            if self._queue_model is not None:
                self._queue_model.resync(book=self.book)
            self._depth_ready.set()
            if not force:
                self._resync_count += 1

    async def _ensure_queue_model(self) -> None:
        if self._hazard_loaded:
            return
        if self.rules.queue_model.lower() != "hazard":
            self._hazard_loaded = True
            return
        hazard_cfg: Dict[str, object] = dict(self._queue_config)
        dt_seconds = self._queue_dt_seconds
        repo: MarketDataRepository | None = None
        try:
            repo = MarketDataRepository(settings=self.settings)
            persistence = HazardPersistence(repo.engine)
            fit = await persistence.latest_fit(self.symbol)
            if fit is not None:
                hazard_cfg = dict(hazard_cfg)
                hazard_cfg["fit"] = fit.to_dict()
                hazard_cfg["rho_min"] = float(fit.rho_min)
                hazard_cfg["rho_max"] = float(fit.rho_max)
                dt_seconds = max(fit.dt_ms / 1000.0, 0.001)
        except Exception:
            pass
        finally:
            if repo is not None:
                await repo.close()

        meta = self.settings.symbol_meta
        self._queue_model = HazardQueueModel(
            symbol=self.symbol,
            tick_size=float(meta.get("tick_size", 0.01)),
            lot_size=float(meta.get("lot_size", 0.0001)),
            dt_seconds=dt_seconds,
            config=hazard_cfg,
        )
        self._queue_dt_seconds = dt_seconds
        self._hazard_loaded = True

    def _is_marketable(self, order: Order, limit_price: float | None) -> bool:
        best_opp = self.book.best_ask() if order.side is OrderSide.BUY else self.book.best_bid()
        if best_opp is None:
            return False
        best_price = best_opp[0]
        if limit_price is None:
            return True
        if order.side is OrderSide.BUY:
            return best_price <= limit_price + 1e-12
        return best_price >= limit_price - 1e-12

    async def _sleep_with_latency(self, base_ms: int) -> None:
        if base_ms <= 0 and self.rules.latency_jitter_ms <= 0:
            return
        jitter = 0.0
        if self.rules.latency_jitter_ms > 0:
            jitter = random.uniform(-self.rules.latency_jitter_ms, self.rules.latency_jitter_ms)
        delay_ms = max(0.0, base_ms + jitter)
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000)

    def metrics_snapshot(self) -> dict[str, Any]:
        hazard_stats: dict[str, Any] = {}
        if self._queue_model is not None:
            hazard_stats = self._queue_model.metrics_snapshot()
            hazard_stats.setdefault("mode", getattr(self.rules, "queue_model", "hazard"))
            hazard_stats.setdefault("rho_min", getattr(self._queue_model, "rho_min", None))
            hazard_stats.setdefault("rho_max", getattr(self._queue_model, "rho_max", None))
            hazard_stats.setdefault("rho_mean", None)
        return {
            "resync_count": self._resync_count,
            "events_processed": self._events_processed,
            "engine_dt_ms_mean": self._queue_dt_seconds * 1000.0,
            "hazard": hazard_stats,
        }


__all__ = ["L2Engine"]
