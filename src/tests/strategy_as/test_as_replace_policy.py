"""Behaviour tests for the quote router (replace thresholds)."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import Any, List, Tuple

import pytest

from core.types import OrderSide
from oms.orders import OrderManager
from tests.offline_market import feature_snapshot

router_mod = importlib.import_module("strategy.as.router")
quoting_mod = importlib.import_module("strategy.as.quoting")
QuoteRouter = router_mod.QuoteRouter
QuoteCandidate = quoting_mod.QuoteCandidate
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
    def record_cancel(self, ts: datetime) -> None:
        pass


def _router() -> Any:
    replace_cfg = ReplaceConfig.from_mapping(
        {
            "w": {"drift": 0.25, "ofi": 0.25, "vol": 0.2, "spread_gap": 0.2, "ttl": 0.1},
            "theta": 0.65,
            "min_hold_ms": 400,
        }
    )
    return QuoteRouter(
        bus=DummyBus(),
        order_manager=OrderManager(venue="binance_spot", symbol="BTCUSDC", allowed_tifs={"DAY"}),
        ttl_ms=1000,
        tick_size=0.01,
        exposures=DummyExposures(),
        inventory_manager=DummyInventory(),
        replace_config=replace_cfg,
        ev_replace_threshold_bps=0.1,
        replace_cooldown_ms=0.0,
    )


@pytest.mark.asyncio
async def test_router_replaces_on_tick_difference() -> None:
    router = _router()
    bus, exposures = router.bus, router._exposures

    now = datetime.now(timezone.utc)
    first = QuoteCandidate(side=OrderSide.BUY, price=100.00, quantity=0.01, delta_ticks=2)
    await router.process(quotes=[first], now=now, mid=100.05, snapshot=feature_snapshot(100.05))
    assert [topic for topic, _ in bus.messages] == ["orders_in"]
    bus.messages.clear()

    placed = router.active_quote(OrderSide.BUY)
    assert placed is not None

    # Move price by more than one tick -> trigger cancel & new order
    updated = QuoteCandidate(
        side=OrderSide.BUY, price=100.03, quantity=0.01, delta_ticks=1, ev_bps=1.0
    )
    replace_now = now + timedelta(milliseconds=600)
    reactive_snapshot = feature_snapshot(100.05, prev_mid=99.90, sigma=0.012, ofi_0p5=1.0)
    await router.process(quotes=[updated], now=replace_now, mid=100.05, snapshot=reactive_snapshot)
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    # The first order can still trade, so its exposure lasts until the cancel is confirmed.
    assert not exposures.stopped
    cancelled = placed.order
    cancelled.mark_cancelled(replace_now)
    await router.on_order_update(cancelled)
    assert exposures.stopped == [cancelled.order_id]


@pytest.mark.asyncio
async def test_replace_score_thresholds_respects_theta_and_counts_saves() -> None:
    router = _router()
    bus = router.bus

    now = datetime.now(timezone.utc)
    initial = QuoteCandidate(side=OrderSide.BUY, price=100.00, quantity=0.01, delta_ticks=2)
    await router.process(quotes=[initial], now=now, mid=100.05, snapshot=feature_snapshot(100.05))
    assert [topic for topic, _ in bus.messages] == ["orders_in"]
    bus.messages.clear()

    state = router.active_quote(OrderSide.BUY)
    assert state is not None

    # Low score: drift/offside flow ~0, spread gap contributes but stays below theta
    state.ts_created = now - timedelta(milliseconds=100)
    low_candidate = QuoteCandidate(side=OrderSide.BUY, price=100.01, quantity=0.01, delta_ticks=1)
    await router.process(
        quotes=[low_candidate],
        now=now + timedelta(milliseconds=500),
        mid=100.05,
        snapshot=feature_snapshot(100.05, sigma=0.002),
    )
    assert not bus.messages  # no cancel / replace triggered
    assert router.metrics_snapshot()["replaces_saved"] == 1

    # High score after min_hold: strong drift + sellers pressing on the bid force replacement
    state.ts_created = now - timedelta(milliseconds=1200)
    high_candidate = QuoteCandidate(side=OrderSide.BUY, price=100.04, quantity=0.012, delta_ticks=0)
    await router.process(
        quotes=[high_candidate],
        now=now + timedelta(milliseconds=1300),
        mid=100.05,
        snapshot=feature_snapshot(100.05, prev_mid=99.95, ofi_0p5=-1.0),
    )
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    metrics = router.metrics_snapshot()
    assert metrics["orders_replaced"] == 1
    assert metrics["replaces_saved"] == 1  # low-score pass counted once
