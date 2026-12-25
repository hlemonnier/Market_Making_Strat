"""Orders must respect the caller's limit price and the inventory cap.

Failure modes covered:
- a sell limit rounds down a tick, below the price the caller accepted
- float noise moves a price or size that is already on the grid
- open orders are ignored by the inventory cap, so several can breach it together
- an order that reduces an oversized position is rejected
"""

import pytest

from core.types import CancelRequest, OrderSide, OrderStatus, OrderType
from core.utils import quantize
from oms.risk import RiskManager
from simulator.l2_engine import L2Engine
from tests.offline_market import (
    FakeBinanceRest,
    depth,
    engine_session,
    make_order,
    rest_snapshot,
)


def _risk() -> RiskManager:
    return RiskManager(
        lot_size=0.0001,
        tick_size=0.01,
        min_notional=10.0,
        max_inventory=2.0,
        min_notional_buffer=1.0,
        maker_fee_bps=0.2,
        taker_fee_bps=0.2,
    )


@pytest.mark.parametrize(
    ("side", "price", "expected"),
    [
        (OrderSide.BUY, 100.017, 100.01),
        (OrderSide.SELL, 100.013, 100.02),
        (OrderSide.BUY, 100.10999999999999, 100.11),
        (OrderSide.SELL, 100.11000000000001, 100.11),
    ],
)
def test_limit_prices_round_away_from_the_market(side, price, expected) -> None:
    rounded, _ = _risk().validate(side=side, order_type=OrderType.LIMIT, price=price, quantity=1.0)
    assert rounded == expected


def test_a_market_order_needs_the_minimum_notional_at_its_reference_price() -> None:
    with pytest.raises(ValueError, match="below venue minimum"):
        _risk().validate(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            price=None,
            quantity=0.02,
            reference_price=100.0,
        )


def test_quantize_absorbs_float_noise_only() -> None:
    assert quantize(0.7 + 0.1, 0.1) == 0.8
    assert quantize(0.0012 - 1e-6, 0.0001) == 0.0011


@pytest.mark.asyncio
async def test_open_orders_count_towards_the_inventory_cap(monkeypatch) -> None:
    rest = FakeBinanceRest([rest_snapshot(10, bids=[(99.9, 9.0)], asks=[(100.1, 9.0)])])
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)
    async with engine_session(L2Engine, risk={"max_inventory": 2.0}) as session:
        await session.send(make_order("a", OrderSide.BUY, 1.5, 100.0))
        second = await session.send(make_order("b", OrderSide.BUY, 1.5, 100.0))
        assert second.status is OrderStatus.REJECTED
        # The opposite side has its own headroom.
        await session.send(make_order("c", OrderSide.SELL, 1.5, 100.2))

        await session.bus.publish("order_cancel", CancelRequest(order_id="a"))
        third = await session.send(make_order("d", OrderSide.BUY, 1.5, 100.0))
        assert third.status is OrderStatus.WORKING
        await session.market(depth(11, 11, asks=[(99.95, 9.0)]))
        assert session.position() == pytest.approx(1.5)


def test_reducing_an_oversized_position_is_allowed() -> None:
    risk = _risk()
    risk.apply_fill(side=OrderSide.BUY, quantity=2.5)
    risk.validate(side=OrderSide.SELL, order_type=OrderType.LIMIT, price=100.0, quantity=0.2)
    with pytest.raises(ValueError, match="Inventory cap"):
        risk.validate(side=OrderSide.BUY, order_type=OrderType.LIMIT, price=100.0, quantity=0.2)
    with pytest.raises(ValueError, match="Inventory cap"):
        risk.validate(side=OrderSide.SELL, order_type=OrderType.LIMIT, price=100.0, quantity=5.0)
