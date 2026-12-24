"""In a live session, a cancel can land while the engine waits for a fill to be stored.

Failure modes covered:
- two quotes expire together, one is cancelled meanwhile, and the market data task dies
- a cancelled order fills, because it was picked before the cancel
- a filled order is reported as cancelled, or an order ends twice
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from core.types import CancelRequest, OrderSide, OrderStatus
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from tests.offline_market import (
    T0,
    EngineSession,
    FakeBinanceRest,
    bbo,
    depth,
    engine_session,
    make_order,
    rest_snapshot,
    trade,
)


def _cancel_during(session: EngineSession, topic: str, order_id: str) -> None:
    """Have a cancel land while the first message of ``topic`` is being handled."""

    requests = [CancelRequest(order_id)]

    async def handler(_: Any) -> None:
        if requests:
            await session.bus.publish("order_cancel", requests.pop())

    session.bus.subscribe(topic, handler)


@pytest.mark.asyncio
async def test_a_cancel_during_the_expiry_of_another_quote() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(100.0, 100.1))
        for name, side, price in (("bid", OrderSide.BUY, 99.9), ("ask", OrderSide.SELL, 100.2)):
            order = make_order(name, side, 1.0, price)
            order.ttl_ms = 1_800
            await session.send(order)
        session.updates.clear()
        _cancel_during(session, "order_updates", "ask")
        await session.market(bbo(100.0, 100.1, ts=T0 + timedelta(milliseconds=1_800)))
        assert sorted(session.updates) == [
            ("ask", OrderStatus.CANCELLED),
            ("bid", OrderStatus.CANCELLED),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_cls", [L1Engine, L2Engine])
async def test_an_order_cancelled_during_another_fill_does_not_trade(
    monkeypatch, engine_cls
) -> None:
    rest = FakeBinanceRest([rest_snapshot(10, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)])])
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)
    live_l2 = engine_cls is L2Engine
    async with engine_session(engine_cls) as session:
        await session.market(depth(11, 11) if live_l2 else bbo(100.0, 100.1))
        await session.send(make_order("first", OrderSide.BUY, 1.0, 99.9))
        await session.send(make_order("second", OrderSide.BUY, 1.0, 99.9))
        _cancel_during(session, "fills", "second")
        await session.market(bbo(99.5, 99.6) if live_l2 else trade(99.5))
        assert session.filled("first") == 1.0
        assert session.filled("second") == 0
        assert session.updates[-2:] == [
            ("second", OrderStatus.CANCELLED),
            ("first", OrderStatus.FILLED),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("traded", "outcome"), [(9.0, OrderStatus.FILLED), (0.5, OrderStatus.CANCELLED)]
)
async def test_an_order_ends_once_when_its_fill_crosses_its_cancel(traded, outcome) -> None:
    async with engine_session(L1Engine, queue_model="trades") as session:
        await session.market(bbo(100.0, 100.1, bid_qty=1.0))
        await session.send(make_order("bid", OrderSide.BUY, 1.0, 100.0))
        session.updates.clear()
        _cancel_during(session, "fills", "bid")
        event = trade(100.0, 1.0 + traded)  # One was ahead in the queue.
        event.payload["aggressor"] = "S"  # type: ignore[index]
        await session.market(event)
        assert session.filled() == min(traded, 1.0)
        assert session.updates == [("bid", outcome)]
