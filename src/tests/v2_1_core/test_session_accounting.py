"""Single-symbol and multi-symbol accounting must agree and reconcile.

Failure modes covered:
- SessionAccounting cannot be used because it is not a dataclass
- single-symbol and multi-symbol accounting disagree on the same events
"""

import pytest

from accounting.reporting import MultiSessionAccounting, SessionAccounting
from core.types import Fill, OrderSide
from tests.offline_market import SYMBOL, T0, VENUE, bbo


def _fill(side: OrderSide, price: float, quantity: float, fee: float) -> Fill:
    return Fill(
        order_id="o",
        symbol=SYMBOL,
        venue=VENUE,
        side=side,
        price=price,
        quantity=quantity,
        fee=fee,
        liquidity="maker",
        ts_event=T0,
        ts_ingest=T0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("mark_mode", "mark"), [("bid_ask", 101.0), ("mid", 101.5)])
async def test_round_trip_and_open_position_reconcile(mark_mode: str, mark: float) -> None:
    single = SessionAccounting(mark_mode=mark_mode)
    multi = MultiSessionAccounting(mark_mode=mark_mode, seed_symbols=(SYMBOL,))
    for book in (single, multi):
        await book.on_market_data(bbo(101.0, 102.0))
        await book.on_fill(_fill(OrderSide.BUY, 100.0, 2.0, 0.02))
        await book.on_fill(_fill(OrderSide.SELL, 103.0, 1.0, 0.01))

    expected = -2.0 * 100.0 + 1.0 * 103.0 - 0.03 + 1.0 * mark
    report = single.snapshot()
    assert report.total_pnl == pytest.approx(expected)
    assert report.notional_traded == pytest.approx(303.0)
    assert report.bps_net == pytest.approx(expected / 303.0 * 10_000)
    assert report.bps == pytest.approx((expected + 0.03) / 303.0 * 10_000)
    assert multi.snapshot().total.total_pnl == pytest.approx(report.total_pnl)
    assert SessionAccounting().ledger is not SessionAccounting().ledger
