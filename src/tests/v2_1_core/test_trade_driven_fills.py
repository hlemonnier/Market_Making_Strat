"""Resting orders must follow the market's own trades.

Failure modes covered:
- a trade beyond the order's price leaves the order unfilled until a depth diff arrives
- an order fills before the quantity queued ahead of it has traded
- one trade fills more than its own quantity, or fills the wrong side
- the queue of a level that L1 data does not show is taken as empty
- without the hazard model, a quote never expires
- a live L2 engine lets the strategy cancel a quote that the best price has already passed
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from core.types import EventType, MarketDataEvent, OrderSide, OrderStatus
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from tests.offline_market import (
    T0,
    FakeBinanceRest,
    bbo,
    depth,
    engine_session,
    make_order,
    rest_snapshot,
)


def tape(price: float, quantity: float, aggressor: str = "S", ms: int = 0) -> MarketDataEvent:
    ts = T0 + timedelta(milliseconds=ms)
    payload: dict[str, object] = {"price": price, "quantity": quantity, "aggressor": aggressor}
    event = bbo(1.0, 2.0, ts=ts)
    return replace(event, type=EventType.TRADE, payload=payload)


@pytest.mark.asyncio
async def test_l1_order_waits_for_its_queue_then_fills_from_trades() -> None:
    async with engine_session(L1Engine, queue_model="trades") as session:
        await session.market(bbo(100.0, 100.1, bid_qty=5.0))
        await session.send(make_order("bid", OrderSide.BUY, 1.0, 100.0))

        await session.market(tape(100.0, 9.0, aggressor="B"))  # A buyer does not hit bids.
        await session.market(tape(100.0, 3.0))
        assert session.filled() == 0
        await session.market(tape(100.0, 2.5))  # 2 were still ahead.
        assert session.filled() == pytest.approx(0.5)
        await session.market(tape(100.0, 9.0))
        assert session.filled() == pytest.approx(1.0)
        assert {(f.price, f.liquidity) for f in session.fills} == {(100.0, "maker")}


@pytest.mark.asyncio
async def test_l1_queue_shrinks_when_the_level_shows_less() -> None:
    async with engine_session(L1Engine, queue_model="trades") as session:
        await session.market(bbo(100.0, 100.1, bid_qty=5.0))
        await session.send(make_order("bid", OrderSide.BUY, 1.0, 100.0))
        await session.market(bbo(100.0, 100.1, bid_qty=1.0), bbo(100.0, 100.1, bid_qty=8.0))
        await session.market(tape(100.0, 1.5))
        assert session.filled() == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_l1_does_not_fill_from_a_level_it_cannot_see() -> None:
    async with engine_session(L1Engine, queue_model="trades") as session:
        await session.market(bbo(100.0, 100.1))
        await session.send(make_order("deep", OrderSide.BUY, 1.0, 99.5))
        await session.market(tape(99.5, 50.0))
        assert session.filled() == 0
        # The level becomes the best one: its displayed quantity is the queue.
        await session.market(bbo(99.5, 99.6, bid_qty=2.0), tape(99.5, 2.25))
        assert session.filled() == pytest.approx(0.25)


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_model", ["none", "trades"])
async def test_a_trade_through_the_price_fills_the_whole_order(queue_model) -> None:
    async with engine_session(L1Engine, queue_model=queue_model) as session:
        await session.market(bbo(100.0, 100.1, bid_qty=5.0, ask_qty=5.0))
        await session.send(make_order("bid", OrderSide.BUY, 1.0, 99.9))
        await session.send(make_order("ask", OrderSide.SELL, 1.0, 100.4))
        await session.market(tape(99.8, 0.1))
        assert session.filled("bid") == 1.0
        assert session.filled("ask") == 0
        await session.market(tape(100.5, 0.1, aggressor="B"))
        assert session.filled("ask") == 1.0
        assert [f.price for f in session.fills] == [99.9, 100.4]


@pytest.mark.asyncio
async def test_one_trade_is_shared_between_orders_at_a_price() -> None:
    async with engine_session(L1Engine, queue_model="trades") as session:
        await session.market(bbo(100.0, 100.1, bid_qty=1.0))
        await session.send(make_order("first", OrderSide.BUY, 1.0, 100.0))
        await session.send(make_order("second", OrderSide.BUY, 1.0, 100.0))
        await session.market(tape(100.0, 2.5))
        assert session.filled("first") == pytest.approx(1.0)
        assert session.filled("second") == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_quotes_expire_without_the_hazard_model() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(100.0, 100.1))
        order = make_order("bid", OrderSide.BUY, 1.0, 99.9)
        order.ttl_ms = 1_800
        await session.send(order)
        await session.market(bbo(100.0, 100.1, ts=T0 + timedelta(milliseconds=1_700)))
        assert order.status is not OrderStatus.CANCELLED
        await session.market(bbo(100.0, 100.1, ts=T0 + timedelta(milliseconds=1_800)))
        assert order.status is OrderStatus.CANCELLED


@pytest.mark.asyncio
async def test_live_l2_fills_as_soon_as_the_best_price_passes(monkeypatch) -> None:
    rest = FakeBinanceRest([rest_snapshot(10, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)])])
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)
    async with engine_session(L2Engine, queue_model="trades") as session:
        await session.market(depth(11, 11))
        await session.send(make_order("bid", OrderSide.BUY, 1.0, 100.0))
        await session.market(bbo(99.8, 100.0))  # The ask only touches the order.
        assert session.filled() == 0
        await session.market(bbo(99.5, 99.6))
        assert session.filled() == 1.0
        assert session.fills[0].price == 100.0
