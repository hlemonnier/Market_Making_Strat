"""A quote must leave when the market reaches it, and count once when it does.

Failure modes covered:
- a quote stays although the mid has come next to it, because distances date from placement
- flow against the quote lowers its replacement score instead of raising it
- a cancel counts twice towards the kill switch when the venue answers during the request
- a fill during the cancel is missing from the exposures
- the end of an order is reported again while the first report is being stored, and the
  strategy stops
- the fills that triggered a kill switch trigger it again when the cooldown ends
"""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta
from typing import Any

import pytest

from core.types import Fill, Order, OrderSide
from oms.orders import OrderManager
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository

config_mod = importlib.import_module("strategy.as.config_v15")
features_mod = importlib.import_module("strategy.as.features")
inventory_mod = importlib.import_module("strategy.as.inventory")
quoting_mod = importlib.import_module("strategy.as.quoting")
router_mod = importlib.import_module("strategy.as.router")
ExposureLogger = importlib.import_module("strategy.as.exposures").ExposureLogger


class Venue:
    """Answer a cancel request while it is being published, like a live engine."""

    def __init__(self) -> None:
        self.router: Any = None
        self.orders: dict[str, Order] = {}
        self.cancelled: list[str] = []
        self.fill_first = False

    async def publish(self, topic: str, payload: Any) -> None:
        if topic == "orders_in":
            self.orders[payload.order_id] = payload
            return
        order = self.orders[payload.order_id]
        if self.fill_first:
            self.router._exposures.record_fill(order_id=order.order_id, quantity=0.001, ts=T0)
        order.mark_cancelled(T0)
        self.cancelled.append(order.order_id)
        await self.router.on_order_update(order)


class FixedClock:
    def now(self) -> datetime:
        return T0


def _session() -> tuple[Any, Venue, Any, MemoryRepository]:
    repo, venue = MemoryRepository(), Venue()
    limits = inventory_mod.KillSwitchConfig(
        max_drawdown_usd=1e9, max_sigma_p99=1.0, max_cancels_per_min=10_000
    )
    inventory = inventory_mod.InventoryManager(
        qmax=1.0,
        kill_switch=limits,
        advanced=config_mod.KillSwitchV15Config.from_mapping(
            {"tox_bps_500ms": -1.0, "tox_min_fills": 2, "cooldown_s": 60}
        ),
    )
    venue.router = router_mod.QuoteRouter(
        bus=venue,
        order_manager=OrderManager(venue=VENUE, symbol=SYMBOL, allowed_tifs={"DAY"}),
        ttl_ms=1_800,
        maker_tif="DAY",
        tick_size=0.01,
        exposures=ExposureLogger(repo=repo, symbol=SYMBOL, tick_size=0.01),
        inventory_manager=inventory,
        replace_config=config_mod.ReplaceConfig.from_mapping({"theta": 0.7, "min_hold_ms": 1_000}),
        clock=FixedClock(),
    )
    return venue.router, venue, inventory, repo


def _snapshot(mid: float, ofi: float = 0.0) -> Any:
    return features_mod.FeatureSnapshot(
        mid=mid,
        prev_mid=mid,
        bid=mid - 0.01,
        ask=mid + 0.01,
        bid_size=1.0,
        ask_size=1.0,
        spread=0.02,
        sigma=1e-4,
        sigma_p50=1e-4,
        ofi_0p5=ofi,
        imbalance=0.5,
        depth_median_bid=1.0,
        depth_median_ask=1.0,
        mid_velocity=0.0,
        ts=T0,
    )


def _quote(price: float) -> Any:
    return quoting_mod.QuoteCandidate(
        side=OrderSide.BUY,
        price=price,
        quantity=0.01,
        delta_ticks=100,
        metadata={"ev_bps_est": 1.0},
    )


async def _step(router: Any, price: float, mid: float, ms: int, ofi: float = 0.0) -> None:
    now = T0 + timedelta(milliseconds=ms)
    await router.process(quotes=[_quote(price)], now=now, mid=mid, snapshot=_snapshot(mid, ofi))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mid", "replaced"),
    [(100.0, False), (99.5, False), (99.2, True), (100.5, False)],
    ids=["still", "halfway", "next-to-the-quote", "moved-away"],
)
async def test_a_quote_reached_by_the_market_is_replaced_at_once(mid, replaced) -> None:
    router, venue, _, _ = _session()
    await _step(router, 99.0, 100.0, 0)
    await _step(router, mid - 1.0, mid, 120)  # Well before min_hold_ms.
    assert bool(venue.cancelled) is replaced
    assert router.active_quote(OrderSide.BUY).price == (mid - 1.0 if replaced else 99.0)


@pytest.mark.asyncio
async def test_an_expired_quote_is_replaced_without_an_ev_gain() -> None:
    router, venue, _, _ = _session()
    await _step(router, 99.0, 100.0, 0)
    await _step(router, 99.0, 100.0, 1_700)
    assert not venue.cancelled
    await _step(router, 99.0, 100.0, 1_800)
    assert len(venue.cancelled) == 1


@pytest.mark.asyncio
async def test_only_flow_against_the_quote_raises_its_score() -> None:
    router, _, _, _ = _session()
    await _step(router, 99.0, 100.0, 0)
    terms = []
    for ofi in (-0.6, 0.6):
        await _step(router, 99.0, 100.0, 120, ofi)
        terms.append(router.active_quote(OrderSide.BUY).score_breakdown["ofi"])
    assert terms == [0.6, 0.0]


@pytest.mark.asyncio
async def test_a_cancel_counts_once_and_keeps_its_late_fill() -> None:
    router, venue, inventory, repo = _session()
    venue.fill_first = True
    await _step(router, 99.0, 100.0, 0)
    await router.process(quotes=[], now=T0, mid=100.0, snapshot=_snapshot(100.0))
    assert len(venue.cancelled) == 1
    assert len(inventory.cancel_timestamps) == 1
    assert [row["fills_cnt"] for row in repo.exposures] == [1]
    assert router.metrics_snapshot()["cancel_latency_ms"] == [0.0]


@pytest.mark.asyncio
async def test_an_order_that_ends_twice_counts_once(monkeypatch) -> None:
    router, _, _, repo = _session()
    await _step(router, 99.0, 100.0, 0)
    order = router.active_quote(OrderSide.BUY).order
    store = repo.insert_exposure_batch

    async def slow_store(rows: Any) -> int:
        await router.on_order_update(order)
        return await store(rows)

    monkeypatch.setattr(repo, "insert_exposure_batch", slow_store)
    await router.process(quotes=[], now=T0, mid=100.0, snapshot=_snapshot(100.0))
    assert not router._cancelling
    assert len(repo.exposures) == 1
    assert router.metrics_snapshot()["cancel_latency_ms"] == [0.0]


def _fill(ts: datetime) -> Fill:
    return Fill("o", SYMBOL, VENUE, OrderSide.BUY, 100.0, 0.01, 0.0, "maker", ts, ts)


def test_kill_switch_resumes_after_its_cooldown() -> None:
    _, _, inventory, _ = _session()
    inventory.record_toxicity(T0, -5.0)
    assert not inventory.kill_switch_triggered(sigma=0.0, now=T0)  # One fill proves nothing.
    inventory.record_toxicity(T0, -5.0)
    assert inventory.kill_switch_triggered(sigma=0.0, now=T0)
    assert inventory.kill_switch_triggered(sigma=0.0, now=T0 + timedelta(seconds=59))
    assert not inventory.kill_switch_triggered(sigma=0.0, now=T0 + timedelta(seconds=60))
    assert inventory.metrics_snapshot(T0)["toxic_bps_500ms_session_mean"] == -5.0


def test_a_side_reduces_the_position_only_against_it() -> None:
    _, _, inventory, _ = _session()
    assert not inventory.reduces(OrderSide.BUY) and not inventory.reduces(OrderSide.SELL)
    inventory.record_fill(_fill(T0))
    assert inventory.reduces(OrderSide.SELL) and not inventory.reduces(OrderSide.BUY)
