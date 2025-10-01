"""Main quoting loop for the Avellaneda–Stoikov strategy."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from core.config import Settings
from core.eventbus import EventBus
from core.types import Fill, MarketDataEvent, Order, OrderSide, OrderStatus, OrderType
from oms.orders import OrderManager
from oms.risk import RiskManager
from simulator.book import OrderBook
from simulator.rules import PaperRules
from strategy.mm_as.params import AvellanedaStoikovParams
from strategy.mm_as.quotes import compute_quotes


@dataclass
class AvellanedaStoikovController:
    settings: Settings
    rules: PaperRules
    bus: EventBus
    symbol: str
    refresh_ms: int
    params: AvellanedaStoikovParams = field(init=False)
    order_manager: OrderManager = field(init=False)
    risk: RiskManager = field(init=False)
    default_tif: str = field(init=False)

    def __post_init__(self) -> None:
        self.params = AvellanedaStoikovParams.from_settings(self.settings)
        meta = self.settings.symbol_meta
        risk_cfg = self.rules.risk
        self.risk = RiskManager(
            lot_size=float(meta.get("lot_size", 0.0001)),
            tick_size=float(meta.get("tick_size", 0.01)),
            min_notional=float(meta.get("min_notional", 10.0)),
            max_inventory=float(risk_cfg.get("max_inventory", float("inf"))),
            min_notional_buffer=float(risk_cfg.get("min_notional_buffer", 1.0)),
            maker_fee_bps=float(self.rules.maker_fee_bps),
            taker_fee_bps=float(self.rules.taker_fee_bps),
            enforce_bands=bool(risk_cfg.get("enforce_bands", False)),
        )
        self.default_tif = next(iter(self.rules.tif_allowed), "DAY")
        self.order_manager = OrderManager(
            venue=self.settings.venue_key,
            symbol=self.symbol,
            allowed_tifs=self.rules.tif_allowed,
        )
        self.book = OrderBook(symbol=self.symbol)
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("fills", self._on_fill)
        self.bus.subscribe("order_updates", self._on_order_update)

    async def run(self) -> None:
        while True:
            await self._quote_once()
            await asyncio.sleep(self.refresh_ms / 1000)

    async def _quote_once(self) -> None:
        mid = self._mid_price()
        if mid is None:
            return
        if any(order.status in {OrderStatus.WORKING, OrderStatus.PARTIAL} for order in self.order_manager.open_orders()):
            return

        bid_px, bid_qty, ask_px, ask_qty = compute_quotes(
            params=self.params,
            mid_price=mid,
            volatility=0.001,
            inventory=self.risk.inventory,
            lot_size=self.risk.lot_size,
            tick_size=self.risk.tick_size,
        )
        orders: list[Order] = []
        for side, price, qty in (
            (OrderSide.BUY, bid_px, bid_qty),
            (OrderSide.SELL, ask_px, ask_qty),
        ):
            try:
                adj_price, adj_qty = self.risk.validate(
                    side=side,
                    order_type=OrderType.LIMIT,
                    price=price,
                    quantity=qty,
                )
            except ValueError:
                continue
            if adj_qty <= 0:
                continue
            orders.append(self._build_order(side, adj_price or 0.0, adj_qty))

        if not orders:
            return

        for order in orders:
            await self.bus.publish("orders_in", order)

    def _build_order(self, side: OrderSide, price: float, quantity: float) -> Order:
        return self.order_manager.create(
            side=side,
            price=price,
            quantity=quantity,
            order_type=OrderType.LIMIT,
            tif=self.default_tif,
        )

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.symbol:
            return
        payload = event.payload
        bid_price = float(payload.get("bid_price", 0.0))
        bid_qty = float(payload.get("bid_qty", 0.0))
        ask_price = float(payload.get("ask_price", 0.0))
        ask_qty = float(payload.get("ask_qty", 0.0))
        if bid_price > 0:
            self.book.update_bid(bid_price, bid_qty)
        if ask_price > 0:
            self.book.update_ask(ask_price, ask_qty)

    async def _on_fill(self, fill: Fill) -> None:
        if fill.symbol != self.symbol:
            return
        self.risk.apply_fill(side=fill.side, quantity=fill.quantity)
        order = self.order_manager.get(fill.order_id)
        if order:
            order.quantity_filled = min(order.quantity, order.quantity_filled + fill.quantity)
            order.status = OrderStatus.FILLED if order.quantity_filled >= order.quantity else OrderStatus.PARTIAL

    async def _on_order_update(self, order: Order) -> None:
        if order.symbol != self.symbol:
            return
        self.order_manager.register(order)

    def _mid_price(self) -> float | None:
        best_bid = self.book.best_bid()
        best_ask = self.book.best_ask()
        if not best_bid or not best_ask:
            return None
        return (best_bid[0] + best_ask[0]) / 2


__all__ = ["AvellanedaStoikovController"]
