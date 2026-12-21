import pytest

from accounting.pnl import conservative_mark, mid_mark, realised_cash
from core.types import OrderSide
from oms.risk import RiskManager


def test_conservative_vs_mid_marking():
    position = 1.0
    bid = 99.5
    ask = 100.5
    assert conservative_mark(position, bid, ask) == position * bid
    assert mid_mark(position, (bid + ask) / 2) == position * 100.0

    short_pos = -2.0
    assert conservative_mark(short_pos, bid, ask) == short_pos * ask


def test_realised_cash_and_fees_consistency():
    risk = RiskManager(
        lot_size=0.01,
        tick_size=0.01,
        min_notional=10.0,
        max_inventory=10.0,
        min_notional_buffer=1.0,
        maker_fee_bps=1.0,
        taker_fee_bps=5.0,
    )

    cash = 0.0
    position = 0.0

    price = 100.0
    qty = 1.0
    fee = risk.fee(price=price, quantity=qty, liquidity="maker")
    cash += realised_cash(OrderSide.BUY, price, qty) - fee
    position += qty

    bid = 99.5
    ask = 100.5
    unrealised = conservative_mark(position, bid, ask)
    total_pnl = cash + unrealised

    assert fee > 0
    assert cash == -price * qty - fee
    assert total_pnl == pytest.approx(unrealised + cash)
