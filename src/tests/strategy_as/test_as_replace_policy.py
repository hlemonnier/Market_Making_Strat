"""Behaviour tests for the quote router (replace thresholds & TTL)."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

import pytest

from core.types import OrderSide
from oms.orders import OrderManager

router_mod = importlib.import_module("strategy.as.router")
quoting_mod = importlib.import_module("strategy.as.quoting")
QuoteRouter = router_mod.QuoteRouter
QuoteCandidate = quoting_mod.QuoteCandidate
FeatureSnapshot = importlib.import_module("strategy.as.features").FeatureSnapshot
ReplaceConfig = importlib.import_module("strategy.as.config_v15").ReplaceConfig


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

    def observe(self, *, order_id: str, mid: float | None) -> None:
        pass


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
    order_manager = OrderManager(venue="binance_spot", symbol="BTCUSDC", allowed_tifs={"DAY"})
    replace_cfg = ReplaceConfig.from_mapping(
        {
            "w": {"drift": 0.25, "ofi": 0.25, "vol": 0.2, "spread_gap": 0.2, "ttl": 0.1},
            "theta": 0.65,
            "min_hold_ms": 400,
        }
    )
    router = QuoteRouter(
        bus=bus,
        order_manager=order_manager,
        ttl_ms=1000,
        maker_tif="DAY",
        tick_size=0.01,
        exposures=exposures,
        inventory_manager=inventory,
        replace_config=replace_cfg,
        ev_replace_threshold_bps=0.1,
        replace_cooldown_ms=0.0,
    )

    now = datetime.now(timezone.utc)
    base_snapshot = FeatureSnapshot(
        mid=100.05,
        prev_mid=100.05,
        bid=100.00,
        ask=100.10,
        bid_size=1.0,
        ask_size=1.0,
        spread=0.10,
        sigma=0.01,
        sigma_p50=0.01,
        ofi_0p5=0.0,
        imbalance=0.5,
        depth_median_bid=1.0,
        depth_median_ask=1.0,
        mid_velocity=0.0,
        ts=now,
    )
    first = QuoteCandidate(side=OrderSide.BUY, price=100.00, quantity=0.01, delta_ticks=2)
    await router.process(quotes=[first], now=now, mid=100.05, snapshot=base_snapshot)
    assert [topic for topic, _ in bus.messages] == ["orders_in"]
    bus.messages.clear()

    placed = router.active_quote(OrderSide.BUY)
    assert placed is not None

    # Move price by more than one tick -> trigger cancel & new order
    updated = QuoteCandidate(side=OrderSide.BUY, price=100.03, quantity=0.01, delta_ticks=1)
    replace_now = now + timedelta(milliseconds=600)
    reactive_snapshot = FeatureSnapshot(
        mid=100.05,
        prev_mid=99.90,
        bid=100.04,
        ask=100.11,
        bid_size=1.0,
        ask_size=1.0,
        spread=0.07,
        sigma=0.012,
        sigma_p50=0.01,
        ofi_0p5=1.0,
        imbalance=0.6,
        depth_median_bid=1.0,
        depth_median_ask=1.0,
        mid_velocity=0.0,
        ts=replace_now,
    )
    await router.process(quotes=[updated], now=replace_now, mid=100.05, snapshot=reactive_snapshot)
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    # The first order can still trade, so its exposure lasts until the cancel is confirmed.
    assert not exposures.stopped
    cancelled = placed.order
    cancelled.mark_cancelled(replace_now)
    await router.on_order_update(cancelled)
    assert exposures.stopped == [cancelled.order_id]
    bus.messages.clear()

    # Set timestamp beyond TTL to trigger replace even if same price
    state = router.active_quote(OrderSide.BUY)
    assert state is not None
    state.ts_created = now - timedelta(milliseconds=2000)
    ttl_snapshot = FeatureSnapshot(
        mid=100.05,
        prev_mid=100.05,
        bid=100.04,
        ask=100.09,
        bid_size=1.0,
        ask_size=1.0,
        spread=0.05,
        sigma=0.011,
        sigma_p50=0.01,
        ofi_0p5=0.0,
        imbalance=0.5,
        depth_median_bid=1.0,
        depth_median_ask=1.0,
        mid_velocity=0.0,
        ts=now + timedelta(milliseconds=3000),
    )
    await router.process(
        quotes=[updated], now=now + timedelta(milliseconds=3000), mid=100.05, snapshot=ttl_snapshot
    )
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    assert len(inventory.cancels) >= 2
