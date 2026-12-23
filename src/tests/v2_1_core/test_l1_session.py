"""An L1 session must trade against the current top of book, under venue rules.

Failure modes covered:
- the previous best bid or ask survives a new quote, so orders fill at stale prices
- a resting order fills at the better opposite price instead of its own limit
- an order larger than the displayed quantity fills in full
- time in force, post-only and stop cancels are ignored
- lot, tick, minimum notional and inventory limits are not checked
- a cancel that races with a fill marks a filled order as cancelled
"""

import pytest

from core.types import CancelRequest, OrderSide, OrderStatus, OrderType
from simulator.l1_engine import L1Engine
from tests.offline_market import bbo, engine_session, make_order


@pytest.mark.asyncio
async def test_orders_use_the_latest_quote_after_the_market_moves() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(100.0, 100.1), bbo(99.0, 99.1))
        await session.send(make_order("sell", OrderSide.SELL, 1.0, type=OrderType.MARKET))
        assert [fill.price for fill in session.fills] == [99.0]

        await session.market(bbo(101.0, 101.1))
        await session.send(make_order("buy", OrderSide.BUY, 1.0, type=OrderType.MARKET))
        assert [fill.price for fill in session.fills] == [99.0, 101.1]


@pytest.mark.asyncio
async def test_resting_order_fills_at_its_limit_up_to_the_displayed_quantity() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(99.9, 100.1))
        order = await session.send(make_order("rest", OrderSide.BUY, 1.0, 100.0))
        await session.market(bbo(98.9, 99.0, ask_qty=0.4))
        assert [(f.price, f.quantity, f.liquidity) for f in session.fills] == [
            (100.0, 0.4, "maker")
        ]
        assert order.status is OrderStatus.PARTIAL

        await session.market(bbo(98.9, 99.0, ask_qty=5.0))
        assert session.filled("rest") == pytest.approx(1.0)
        assert order.status is OrderStatus.FILLED


@pytest.mark.asyncio
async def test_time_in_force_and_order_type_rules() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(99.9, 100.1, ask_qty=1.0))
        fok = await session.send(make_order("fok", OrderSide.BUY, 1.5, 100.1, tif="FOK"))
        missed = await session.send(make_order("ioc", OrderSide.BUY, 1.0, 100.0, tif="IOC"))
        maker = await session.send(
            make_order("post", OrderSide.BUY, 1.0, 100.1, type=OrderType.POST_ONLY)
        )
        assert (fok.status, missed.status) == (OrderStatus.CANCELLED, OrderStatus.CANCELLED)
        assert maker.status is OrderStatus.REJECTED
        assert session.filled() == 0

        market = await session.send(make_order("mkt", OrderSide.BUY, 1.5, type=OrderType.MARKET))
        assert market.status is OrderStatus.CANCELLED
        assert session.filled("mkt") == pytest.approx(1.0)
        await session.market(bbo(99.0, 99.1, ask_qty=9.0))
        assert session.filled() == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_orders_are_validated_like_the_l2_engine() -> None:
    async with engine_session(
        L1Engine, risk={"max_inventory": 2.0, "min_notional_buffer": 1.0}
    ) as session:
        await session.market(bbo(99.9, 100.1, ask_qty=50.0))
        dust = await session.send(make_order("dust", OrderSide.BUY, 0.01, 100.1))
        large = await session.send(make_order("large", OrderSide.BUY, 2.5, 100.1))
        assert (dust.status, large.status) == (OrderStatus.REJECTED, OrderStatus.REJECTED)
        assert session.filled() == 0

        odd = await session.send(make_order("odd", OrderSide.BUY, 1.00005, 100.107))
        assert (odd.price, odd.quantity) == (100.1, 1.0)


@pytest.mark.asyncio
async def test_cancels_respect_fills_latency_and_stops() -> None:
    async with engine_session(L1Engine, latency_place_ms=30) as session:
        await session.market(bbo(99.9, 100.1, ask_qty=9.0))
        late = make_order("late", OrderSide.BUY, 1.0, 100.1)
        await session.send(late)
        await session.bus.publish("order_cancel", CancelRequest(order_id="late"))
        await session.settle(0.05)
        assert late.status is OrderStatus.CANCELLED
        assert session.filled() == 0

        stop = make_order("stop", OrderSide.BUY, 1.0, 101.0, stop_price=100.5)
        await session.send(stop)
        await session.bus.publish("order_cancel", CancelRequest(order_id="stop"))
        assert stop.status is OrderStatus.CANCELLED
        await session.market(bbo(100.5, 100.6, ask_qty=9.0))
        await session.settle(0.05)
        assert session.filled() == 0


@pytest.mark.asyncio
async def test_filled_order_is_not_reopened_by_a_racing_cancel() -> None:
    async with engine_session(L1Engine, latency_place_ms=20) as session:
        await session.market(bbo(99.9, 100.1))
        order = make_order("race", OrderSide.BUY, 1.0, 100.0)
        await session.bus.publish("orders_in", order)
        await session.settle(0.04)

        async def cancel_soon() -> None:
            await session.settle(0.005)
            await session.bus.publish("order_cancel", CancelRequest(order_id="race"))

        import asyncio

        await asyncio.gather(session.market(bbo(98.9, 99.0, ask_qty=5.0)), cancel_soon())
        assert session.filled("race") == pytest.approx(1.0)
        assert order.status is OrderStatus.FILLED


@pytest.mark.asyncio
async def test_stop_triggers_and_fills_as_taker() -> None:
    async with engine_session(L1Engine) as session:
        await session.market(bbo(99.9, 100.1, ask_qty=9.0))
        stop = await session.send(make_order("stop", OrderSide.BUY, 1.0, 101.0, stop_price=100.5))
        assert session.filled() == 0
        await session.market(bbo(100.5, 100.6, ask_qty=9.0))
        assert [(f.price, f.quantity, f.liquidity) for f in session.fills] == [
            (100.6, 1.0, "taker")
        ]
        assert stop.status is OrderStatus.FILLED
        assert session.fills[0].fee == pytest.approx(
            100.6 * session.engine.rules.taker_fee_bps / 10_000
        )
