"""Validate replacement scoring gate and replace-saving counter."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

import pytest

from core.types import OrderSide
from oms.orders import OrderManager
from tests.strategy_contracts import Snapshot

config_mod = importlib.import_module("strategy.as.config_v15")
features_mod = importlib.import_module("strategy.as.features")
quoting_mod = importlib.import_module("strategy.as.quoting")
router_mod = importlib.import_module("strategy.as.router")

ReplaceConfig = config_mod.ReplaceConfig
FeatureSnapshot = features_mod.FeatureSnapshot
QuoteCandidate = quoting_mod.QuoteCandidate
QuoteRouter = router_mod.QuoteRouter


class DummyBus:
    def __init__(self) -> None:
        self.messages: List[Tuple[str, object]] = []

    async def publish(self, topic: str, payload: object) -> None:
        self.messages.append((topic, payload))


class DummyExposures:
    def start(
        self, *, order, delta_ticks: int, mid: float | None
    ) -> None:  # pragma: no cover - noop
        return None

    async def stop(self, *, order_id: str, ts_end) -> None:  # pragma: no cover - noop
        return None

    def observe(self, *, order_id: str, mid: float | None) -> None:  # pragma: no cover - noop
        return None


class DummyInventory:
    def __init__(self) -> None:
        self.inventory = 0.0
        self.cancels: List[datetime] = []

    def record_cancel(self, ts: datetime) -> None:
        self.cancels.append(ts)


def _snapshot(**overrides: object) -> Snapshot:
    defaults = dict(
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
        ts=datetime.now(timezone.utc),
    )
    defaults.update(overrides)
    return FeatureSnapshot(**defaults)


@pytest.mark.asyncio
async def test_replace_score_thresholds_respects_theta_and_counts_saves() -> None:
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
    initial = QuoteCandidate(side=OrderSide.BUY, price=100.00, quantity=0.01, delta_ticks=2)
    await router.process(quotes=[initial], now=now, mid=100.05, snapshot=_snapshot(ts=now))
    assert [topic for topic, _ in bus.messages] == ["orders_in"]
    bus.messages.clear()

    state = router.active_quote(OrderSide.BUY)
    assert state is not None

    # Low score: drift/offside flow ~0, spread gap contributes but stays below theta
    state.ts_created = now - timedelta(milliseconds=100)
    low_candidate = QuoteCandidate(side=OrderSide.BUY, price=100.01, quantity=0.01, delta_ticks=1)
    low_snapshot = _snapshot(
        ts=now + timedelta(milliseconds=500),
        sigma=0.002,
        sigma_p50=0.01,
        ofi_0p5=0.0,
        prev_mid=100.05,
    )
    await router.process(
        quotes=[low_candidate],
        now=now + timedelta(milliseconds=500),
        mid=100.05,
        snapshot=low_snapshot,
    )
    assert not bus.messages  # no cancel / replace triggered
    assert router.metrics_snapshot()["replaces_saved"] == 1

    # High score after min_hold: strong drift + sellers pressing on the bid force replacement
    bus.messages.clear()
    state.ts_created = now - timedelta(milliseconds=1200)
    high_candidate = QuoteCandidate(side=OrderSide.BUY, price=100.04, quantity=0.012, delta_ticks=0)
    high_snapshot = _snapshot(
        ts=now + timedelta(milliseconds=1300),
        prev_mid=99.95,
        ofi_0p5=-1.0,
        sigma=0.02,
        sigma_p50=0.02,
    )
    await router.process(
        quotes=[high_candidate],
        now=now + timedelta(milliseconds=1300),
        mid=100.05,
        snapshot=high_snapshot,
    )
    assert [topic for topic, _ in bus.messages] == ["order_cancel", "orders_in"]
    metrics = router.metrics_snapshot()
    assert metrics["orders_replaced"] == 1
    assert metrics["replaces_saved"] == 1  # low-score pass counted once
