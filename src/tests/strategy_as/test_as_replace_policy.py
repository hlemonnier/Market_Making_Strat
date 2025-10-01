"""Behaviour tests for the quote router (replace thresholds & TTL)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Tuple

import pytest

from core.types import OrderSide
from oms.orders import OrderManager
from strategy.as_v1.router import QuoteRouter
from strategy.as_v1.quoting import QuoteCandidate


class DummyBus:
    def __init__(self) -> None:
        self.messages: List[Tuple[str, object]] = []

    async def publish(self, topic: str, payload: object) -> None:
        self.messages.append((topic, payload))


class DummyExposures:
    def __init__(self) -> None:
        self.started: List[str] = []
        self.stopped: List[str] = []

    def start(self, *, order, delta_ticks: int, mid: float | None) -> None:
        self.started.append(order.order_id)

    async def stop(self, *, order_id: str, ts_end) -> None:
        self.stopped.append(order_id)


class DummyInventory:
    def __init__(self) -> None:
        self.cancels: List[datetime] = []

    def record_cancel(self, ts: datetime) -> None:
        self.cancels.append(ts)


@pytest.mark.asyncio
async def test_router_replaces_on_tick_difference_and_ttl() -> None:
    bus = DummyBus()
    exposures = DummyExposures()
    inventory = DummyInventory()
    order_manager = OrderManager(venue="binance_spot", symbol="BTCUSDT", allowed_tifs={"DAY"})
    router = QuoteRouter(
        bus=bus,
        order_manager=order_manager,
        ttl_ms=1000,
        maker_tif="DAY",
        tick_size=0.01,
        exposures=exposures,
        inventory_manager=inventory,
        replace_threshold_ticks=1,
    )

    now = datetime.now(timezone.utc)
    first = QuoteCandidate(side=OrderSide.BUY, price=100.00, quantity=0.01, delta_ticks=2)
    await router.process(quotes=[first], now=now, mid=100.05)
    assert [topic for topic, _ in bus.messages] == ["orders_in"]
    bus.messages.clear()

    # Move price by more than one tick -> trigger cancel & new order
    updated = QuoteCandidate(side=OrderSide.BUY, price=100.03, quantity=0.01, delta_ticks=1)
    await router.process(quotes=[updated], now=now + timedelta(milliseconds=200), mid=100.05)
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    assert exposures.stopped  # cancel triggered stop logging
    bus.messages.clear()

    # Set timestamp beyond TTL to trigger replace even if same price
    state = router.active_quote(OrderSide.BUY)
    assert state is not None
    state.ts_created = now - timedelta(milliseconds=2000)
    await router.process(quotes=[updated], now=now + timedelta(milliseconds=3000), mid=100.05)
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    assert len(inventory.cancels) >= 2
