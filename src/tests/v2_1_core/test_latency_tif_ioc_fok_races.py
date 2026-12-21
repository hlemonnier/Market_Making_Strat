from datetime import datetime, timezone

import pytest

from core.config import Settings
from core.eventbus import EventBus
from core.types import Order, OrderSide, OrderStatus, OrderType
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules


def _engine_with_book() -> tuple[L2Engine, list]:
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    bus: EventBus = EventBus()
    rules = PaperRules.from_settings(settings, symbol="BTCUSDC")
    engine = L2Engine(settings=settings, bus=bus, rules=rules, symbol="BTCUSDC")
    engine.book.apply_snapshot(
        bids=[(99.9, 2.0), (99.8, 3.0)],
        asks=[(100.1, 1.0), (100.2, 1.0)],
        last_update_id=5,
    )
    engine._depth_ready.set()
    updates: list = []

    async def on_update(order: Order) -> None:
        updates.append(order)

    async def on_fill(fill):
        _ = fill

    bus.subscribe("order_updates", on_update)
    bus.subscribe("fills", on_fill)
    return engine, updates


@pytest.mark.asyncio
async def test_latency_hook_invoked(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _engine_with_book()
    observed = {}

    async def fake_sleep(self, base_ms: int):
        observed["base"] = base_ms

    monkeypatch.setattr(L2Engine, "_sleep_with_latency", fake_sleep)

    order = Order(
        order_id="lat-1",
        client_id="lat-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=100.1,
        quantity=0.11,
        ts_created=datetime.now(tz=timezone.utc),
    )

    await engine._handle_order(order)
    assert observed.get("base") == engine.rules.latency_place_ms


@pytest.mark.asyncio
async def test_ioc_partial_fill_cancels_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _engine_with_book()

    async def noop_sleep(self, base_ms: int):
        return None

    monkeypatch.setattr(L2Engine, "_sleep_with_latency", noop_sleep)

    order = Order(
        order_id="ioc-1",
        client_id="ioc-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=100.2,
        quantity=3.0,
        ts_created=datetime.now(tz=timezone.utc),
        tif="IOC",
    )
    order.mark_working()
    await engine._process_active_order(order)

    assert order.status is OrderStatus.CANCELLED
    assert order.quantity_filled > 0
    assert order.remaining > 0


@pytest.mark.asyncio
async def test_fok_requires_full_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _engine_with_book()

    async def noop_sleep(self, base_ms: int):
        return None

    monkeypatch.setattr(L2Engine, "_sleep_with_latency", noop_sleep)

    order = Order(
        order_id="fok-1",
        client_id="fok-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=100.2,
        quantity=3.0,
        ts_created=datetime.now(tz=timezone.utc),
        tif="FOK",
    )
    order.mark_working()
    await engine._process_active_order(order)

    assert order.status is OrderStatus.CANCELLED
    assert order.quantity_filled == 0
