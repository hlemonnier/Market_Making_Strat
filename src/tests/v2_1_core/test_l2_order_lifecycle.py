"""L2 orders must end in a venue-valid state and never create liquidity.

Failure modes covered:
- a FOK that cannot fill still removes depth from the book
- an IOC or FOK that is not marketable stays open
- a post-only order walks the book as a taker
- the unfilled part of a market order rests at price 0 and is later "filled" there
- a cancel is lost when it arrives during placement latency, or targets a stop
- a last-trade stop follows the mid instead of the trade price
- two resting orders, or two updates, consume the same displayed quantity
- queue-model fills found on a BBO event are dropped
- crossed fills leave the queue model with a stale remainder, so orders overfill
- a cancel that loses the race against a fill is remembered for the whole session
- a database that cannot be reached stops an engine that has configured coefficients
"""

import asyncio
from datetime import timedelta

import pytest

from core.types import CancelRequest, OrderSide, OrderStatus, OrderType
from simulator.l2_engine import L2Engine
from simulator.queue_model.hazard import HazardQueueModel
from tests.offline_market import (
    T0,
    FakeBinanceRest,
    bbo,
    depth,
    engine_session,
    make_order,
    rest_snapshot,
    trade,
    without_hazard_fit,
)

BIDS = [(99.9, 4.0), (99.8, 3.0)]
ASKS = [(100.1, 1.0), (100.2, 1.0)]


@pytest.fixture(autouse=True)
def _rest(monkeypatch: pytest.MonkeyPatch) -> None:
    without_hazard_fit(monkeypatch)
    rest = FakeBinanceRest([rest_snapshot(10, bids=BIDS, asks=ASKS)])
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)


@pytest.mark.asyncio
async def test_unfilled_fok_leaves_the_book_intact() -> None:
    async with engine_session(L2Engine, risk={"max_inventory": 100.0}) as session:
        fok = await session.send(make_order("fok", OrderSide.BUY, 3.0, 100.2, tif="FOK"))
        assert fok.status is OrderStatus.CANCELLED
        assert session.filled() == 0

        market = make_order("mkt", OrderSide.BUY, 2.0, type=OrderType.MARKET)
        await session.send(market)
        assert [(f.price, f.quantity) for f in session.fills] == [(100.1, 1.0), (100.2, 1.0)]
        assert market.status is OrderStatus.FILLED


@pytest.mark.asyncio
async def test_unfilled_part_of_an_ioc_is_cancelled() -> None:
    async with engine_session(L2Engine, risk={"max_inventory": 100.0}) as session:
        order = await session.send(make_order("ioc", OrderSide.BUY, 3.0, 100.2, tif="IOC"))
        assert session.filled() == 2.0
        assert order.status is OrderStatus.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("tif", ["IOC", "FOK"])
async def test_immediate_orders_that_are_not_marketable_are_cancelled(tif: str) -> None:
    async with engine_session(L2Engine) as session:
        order = await session.send(make_order("now", OrderSide.BUY, 1.0, 100.0, tif=tif))
        assert order.status is OrderStatus.CANCELLED
        assert ("now", OrderStatus.CANCELLED) in session.updates

        await session.market(depth(11, 11, asks=[(99.95, 5.0)]))
        assert session.filled() == 0


@pytest.mark.asyncio
async def test_post_only_never_takes_liquidity() -> None:
    async with engine_session(L2Engine) as session:
        crossing = make_order("cross", OrderSide.BUY, 1.0, 100.1, type=OrderType.POST_ONLY)
        await session.send(crossing)
        assert crossing.status is OrderStatus.REJECTED
        assert session.filled() == 0

        passive = make_order("rest", OrderSide.BUY, 1.0, 100.0, type=OrderType.POST_ONLY)
        await session.send(passive)
        assert session.filled() == 0
        await session.market(depth(11, 11, asks=[(99.95, 5.0)]))
        assert [(f.price, f.quantity, f.liquidity) for f in session.fills] == [
            (100.0, 1.0, "maker")
        ]


@pytest.mark.asyncio
async def test_market_order_remainder_is_cancelled_instead_of_resting() -> None:
    async with engine_session(L2Engine, risk={"max_inventory": 100.0}) as session:
        order = await session.send(make_order("mkt", OrderSide.SELL, 10.0, type=OrderType.MARKET))
        assert session.filled() == pytest.approx(7.0)
        assert order.status is OrderStatus.CANCELLED

        await session.market(depth(11, 11, bids=[(99.9, 5.0)]))
        assert session.filled() == pytest.approx(7.0)
        assert min(fill.price for fill in session.fills) == 99.8


@pytest.mark.asyncio
async def test_cancel_during_placement_latency_is_honoured() -> None:
    async with engine_session(L2Engine, latency_place_ms=40) as session:
        order = make_order("late", OrderSide.BUY, 1.0, 100.0)
        await session.send(order)
        await session.bus.publish("order_cancel", CancelRequest(order_id="late"))
        await session.settle(0.06)
        assert order.status is OrderStatus.CANCELLED

        await session.market(depth(11, 11, asks=[(99.95, 5.0)]))
        assert session.filled() == 0


@pytest.mark.asyncio
async def test_cancelled_stop_never_triggers() -> None:
    async with engine_session(L2Engine) as session:
        stop = make_order("stop", OrderSide.BUY, 1.0, 100.3, stop_price=100.2)
        await session.send(stop)
        await session.bus.publish("order_cancel", CancelRequest(order_id="stop"))
        assert stop.status is OrderStatus.CANCELLED
        assert ("stop", OrderStatus.CANCELLED) in session.updates

        await session.market(depth(11, 11, asks=[(100.1, 0.0)]))
        assert session.filled() == 0


@pytest.mark.asyncio
async def test_last_trade_stop_follows_trades_not_the_mid() -> None:
    async with engine_session(L2Engine) as session:
        stop = make_order("last", OrderSide.BUY, 0.5, 100.5, stop_price=100.15, trigger_side="last")
        await session.send(stop)
        # The mid moves to 100.2, above the stop, but nothing has traded there.
        await session.market(depth(11, 11, bids=[(100.15, 1.0)], asks=[(100.1, 0.0)]))
        assert session.filled() == 0
        await session.market(trade(100.2))
        assert session.filled("last") == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_stops_trigger_on_both_sides() -> None:
    async with engine_session(L2Engine, queue_model="hazard") as session:
        market = make_order("m", OrderSide.BUY, 1.0, type=OrderType.MARKET, stop_price=100.25)
        limit = make_order("l", OrderSide.SELL, 1.0, 99.9, stop_price=99.95)
        await session.send(market)
        await session.send(limit)
        assert session.filled() == 0
        await session.market(depth(11, 11, asks=[(100.1, 0.0), (100.2, 0.0), (100.3, 0.5)]))
        assert [(f.order_id, f.price, f.quantity, f.liquidity) for f in session.fills] == [
            ("m", 100.3, 0.5, "taker"),
            ("l", 99.9, 1.0, "taker"),
        ]
        assert (market.status, limit.status) == (OrderStatus.CANCELLED, OrderStatus.FILLED)
        assert not session.engine._stop_orders


@pytest.mark.asyncio
async def test_displayed_quantity_fills_resting_orders_once() -> None:
    async with engine_session(L2Engine) as session:
        await session.send(make_order("a", OrderSide.BUY, 1.0, 100.0))
        await session.send(make_order("b", OrderSide.BUY, 1.0, 100.0))
        await session.market(depth(11, 11, asks=[(99.95, 1.0)]))
        assert session.filled() == pytest.approx(1.0)
        # An unrelated update does not replenish the quantity already traded.
        await session.market(depth(12, 12, bids=[(99.0, 1.0)]))
        assert session.filled() == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_queue_fills_found_on_a_bbo_event_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One draw removes a thousandth of the level, so this is just enough to empty it.
    monkeypatch.setattr(HazardQueueModel, "_sample_poisson", lambda self, lam, rng: 1e3)
    async with engine_session(L2Engine, queue_model="hazard") as session:
        order = await session.send(make_order("queued", OrderSide.BUY, 1.0, 99.9))
        await session.market(bbo(99.9, 100.1, ts=T0 + timedelta(milliseconds=50)))
        assert session.filled("queued") == pytest.approx(1.0)
        assert {fill.liquidity for fill in session.fills} == {"maker"}
        assert order.status is OrderStatus.FILLED


@pytest.mark.asyncio
async def test_partial_cross_then_queue_fill_never_overfills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(HazardQueueModel, "_sample_poisson", lambda self, lam, rng: 1e9)
    async with engine_session(L2Engine, queue_model="hazard") as session:
        await session.market(depth(11, 11, bids=[(99.9, 4.0)]))
        order = await session.send(make_order("mixed", OrderSide.BUY, 1.0, 100.0))
        await session.market(depth(12, 12, asks=[(99.95, 0.4)], ts=T0 + timedelta(milliseconds=50)))
        assert session.filled("mixed") == pytest.approx(1.0)
        assert order.quantity_filled == pytest.approx(order.quantity)


@pytest.mark.asyncio
async def test_cancel_that_loses_the_race_is_forgotten() -> None:
    async with engine_session(L2Engine, latency_cancel_ms=30) as session:
        order = await session.send(make_order("race", OrderSide.BUY, 1.0, 100.0))
        cancel = asyncio.create_task(
            session.bus.publish("order_cancel", CancelRequest(order_id="race"))
        )
        await asyncio.sleep(0)  # The cancel is on its way.
        await session.market(depth(11, 11, asks=[(99.95, 5.0)]))
        await cancel
        assert order.status is OrderStatus.FILLED
        assert not session.engine._pending_cancels


@pytest.mark.asyncio
async def test_the_engine_trades_when_no_stored_fit_can_be_read(monkeypatch) -> None:
    async def refused(self: object, symbol: str) -> None:
        raise ConnectionError("no database")

    monkeypatch.setattr("data.storage.repo_hazard.HazardPersistence.latest_fit", refused)
    async with engine_session(L2Engine, queue_model="hazard") as session:
        await session.send(make_order("mkt", OrderSide.BUY, 1.0, type=OrderType.MARKET))
        assert session.filled() == 1.0
