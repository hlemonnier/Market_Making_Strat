from datetime import datetime, timezone

import pytest

from core.config import Settings
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, Order, OrderSide, OrderStatus, OrderType
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules


def _make_engine() -> tuple[L2Engine, list, list]:
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    bus: EventBus = EventBus()
    rules = PaperRules.from_settings(settings, symbol="BTCUSDC")
    engine = L2Engine(settings=settings, bus=bus, rules=rules, symbol="BTCUSDC")
    engine.book.apply_snapshot(
        bids=[(99.9, 4.0), (99.8, 3.0)],
        asks=[(100.1, 2.0), (100.2, 1.0), (100.3, 4.0)],
        last_update_id=10,
    )
    engine._depth_ready.set()
    fills: list = []
    updates: list = []

    async def on_fill(fill):
        fills.append(fill)

    async def on_update(order):
        updates.append(order)

    bus.subscribe("fills", on_fill)
    bus.subscribe("order_updates", on_update)
    return engine, fills, updates


@pytest.mark.asyncio
async def test_market_buy_walks_book_with_vwap():
    engine, fills, _ = _make_engine()
    order = Order(
        order_id="mkt-1",
        client_id="mkt-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.MARKET,
        price=0.0,
        quantity=3.0,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order.mark_working()
    await engine._process_active_order(order)

    assert order.status is OrderStatus.FILLED
    total_qty = sum(fill.quantity for fill in fills)
    assert pytest.approx(total_qty, rel=1e-9) == 3.0
    vwap = sum(fill.price * fill.quantity for fill in fills) / total_qty
    expected_vwap = (100.1 * 2.0 + 100.2 * 1.0) / 3.0
    assert pytest.approx(vwap, rel=1e-12) == expected_vwap
    assert all(fill.liquidity == "taker" for fill in fills)


@pytest.mark.asyncio
async def test_limit_passive_accumulates_partials_with_maker_liquidity():
    engine, fills, _ = _make_engine()
    order = Order(
        order_id="lim-1",
        client_id="lim-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.SELL,
        type=OrderType.LIMIT,
        price=100.4,
        quantity=1.5,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order.mark_working()
    engine._rest_order(order, ts=datetime.now(tz=timezone.utc))

    await engine._register_fills(order, [(100.4, 0.5)], liquidity="maker")
    await engine._register_fills(order, [(100.4, 0.75)], liquidity="maker")
    await engine._register_fills(order, [(100.4, 0.25)], liquidity="maker")

    assert order.status is OrderStatus.FILLED
    assert pytest.approx(order.quantity_filled, rel=1e-12) == 1.5
    assert all(fill.liquidity == "maker" for fill in fills)


@pytest.mark.asyncio
async def test_limit_marketable_trades_as_taker():
    engine, fills, _ = _make_engine()
    order = Order(
        order_id="lim-mkt",
        client_id="lim-mkt",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.SELL,
        type=OrderType.LIMIT,
        price=99.7,
        quantity=2.0,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order.mark_working()
    await engine._process_active_order(order)

    assert order.status is OrderStatus.FILLED
    assert all(fill.liquidity == "taker" for fill in fills)


@pytest.mark.asyncio
async def test_stop_orders_trigger_and_execute(monkeypatch):
    engine, fills, _ = _make_engine()

    stop_market = Order(
        order_id="stop-mkt",
        client_id="stop-mkt",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.MARKET,
        price=0.0,
        quantity=1.0,
        stop_price=100.25,
        ts_created=datetime.now(tz=timezone.utc),
    )
    await engine._handle_order(stop_market)
    assert stop_market.order_id in engine._stop_orders

    stop_limit = Order(
        order_id="stop-lim",
        client_id="stop-lim",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.SELL,
        type=OrderType.LIMIT,
        price=99.9,
        quantity=1.0,
        stop_price=99.95,
        ts_created=datetime.now(tz=timezone.utc),
    )
    await engine._handle_order(stop_limit)
    assert stop_limit.order_id in engine._stop_orders

    update_event = MarketDataEvent(
        type=EventType.DEPTH_UPDATE,
        symbol="BTCUSDC",
        venue="binance_spot",
        ts_event=datetime.now(tz=timezone.utc),
        ts_ingest=datetime.now(tz=timezone.utc),
        payload={
            "first_update_id": 11,
            "final_update_id": 11,
            "bids": [(99.9, 3.5)],
            "asks": [(100.1, 0.0), (100.2, 0.0), (100.3, 0.5)],
        },
    )

    await engine._on_market_data(update_event)

    # Only 0.5 is offered. A market order cannot rest, so the remainder is cancelled.
    assert stop_market.status is OrderStatus.CANCELLED
    assert stop_market.quantity_filled == pytest.approx(0.5)
    assert stop_limit.status in (OrderStatus.PARTIAL, OrderStatus.FILLED)
    assert stop_market.order_id not in engine._stop_orders
    assert stop_limit.order_id not in engine._stop_orders
    assert any(fill.order_id == "stop-mkt" for fill in fills)
    assert any(fill.order_id == "stop-lim" for fill in fills)
