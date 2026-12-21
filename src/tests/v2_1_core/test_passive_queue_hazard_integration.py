from datetime import datetime, timedelta, timezone

import pytest

from core.config import Settings
from core.eventbus import EventBus
from core.types import Fill, Order, OrderSide, OrderStatus, OrderType
from simulator.l2_engine import L2Engine
from simulator.queue_model.hazard import HazardFillEvent, HazardQueueModel
from simulator.rules import PaperRules


def _make_engine(bids, asks) -> tuple[L2Engine, list[Fill]]:
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    bus: EventBus = EventBus()
    rules = PaperRules.from_settings(settings, symbol="BTCUSDC")
    engine = L2Engine(settings=settings, bus=bus, rules=rules, symbol="BTCUSDC")
    engine.book.apply_snapshot(bids=bids, asks=asks, last_update_id=1)
    engine._depth_ready.set()

    fills: list[Fill] = []

    async def on_fill(fill: Fill) -> None:
        fills.append(fill)

    async def on_update(order: Order) -> None:  # pragma: no cover - not used directly
        _ = order

    bus.subscribe("fills", on_fill)
    bus.subscribe("order_updates", on_update)
    return engine, fills


@pytest.mark.asyncio
async def test_hazard_generates_partial_fill_and_tracks_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, fills = _make_engine(
        bids=[(99.9, 3.0), (99.8, 4.0)],
        asks=[(100.1, 2.0), (100.2, 3.0)],
    )
    order = Order(
        order_id="hazard-passive",
        client_id="hazard-passive",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=99.9,
        quantity=1.0,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order.mark_working()
    ts = datetime.now(tz=timezone.utc)
    engine._rest_order(order, ts=ts)

    sequence = iter([2000.0, 2000.0, 0.0, 0.0])

    def deterministic(self: HazardQueueModel, lam: float, rng) -> float:  # type: ignore[override]
        try:
            return next(sequence)
        except StopIteration:
            return lam

    monkeypatch.setattr(HazardQueueModel, "_sample_poisson", deterministic)

    await engine._match_resting_orders(event_ts=ts + timedelta(milliseconds=50))

    assert fills, "hazard should emit at least one fill"
    assert fills[0].liquidity == "maker"
    assert order.status in (OrderStatus.PARTIAL, OrderStatus.FILLED)


@pytest.mark.asyncio
async def test_hazard_rates_slow_down_when_spread_widens(monkeypatch: pytest.MonkeyPatch) -> None:
    tight_engine, _ = _make_engine(
        bids=[(100.0, 3.0), (99.9, 2.5)],
        asks=[(100.1, 2.0), (100.2, 2.5)],
    )
    wide_engine, _ = _make_engine(
        bids=[(100.0, 3.0), (99.8, 2.5)],
        asks=[(100.4, 2.0), (100.5, 2.5)],
    )

    order_a = Order(
        order_id="tight",
        client_id="tight",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.SELL,
        type=OrderType.LIMIT,
        price=100.4,
        quantity=1.0,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order_b = Order(
        order_id="wide",
        client_id="wide",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.SELL,
        type=OrderType.LIMIT,
        price=100.4,
        quantity=1.0,
        ts_created=datetime.now(tz=timezone.utc),
    )
    order_a.mark_working()
    order_b.mark_working()
    ts = datetime.now(tz=timezone.utc)
    tight_engine._rest_order(order_a, ts=ts)
    wide_engine._rest_order(order_b, ts=ts)

    def identity(self: HazardQueueModel, lam: float, rng) -> float:  # type: ignore[override]
        return lam

    monkeypatch.setattr(HazardQueueModel, "_sample_poisson", identity)

    assert tight_engine._queue_model is not None
    assert wide_engine._queue_model is not None
    tight_actions = tight_engine._queue_model.advance(
        ts=ts + timedelta(milliseconds=50), book=tight_engine.book
    )
    wide_actions = wide_engine._queue_model.advance(
        ts=ts + timedelta(milliseconds=50), book=wide_engine.book
    )

    tight_fills = [act for act in tight_actions if isinstance(act, HazardFillEvent)]
    wide_fills = [act for act in wide_actions if isinstance(act, HazardFillEvent)]

    total_tight_qty = sum(fill.quantity for fill in tight_fills)
    total_wide_qty = sum(fill.quantity for fill in wide_fills)
    assert total_tight_qty >= total_wide_qty
