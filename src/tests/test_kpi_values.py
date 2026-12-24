"""KPI values must match figures worked out by hand.

Failure modes covered:
- realised PnL is the cash balance, so an open buy looks like a loss of its full price
- the CLI shows the bid/ask figure when the unrealised PnL at mid is exactly zero
"""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta
from typing import Any

import pytest

from analytics import KPIAggregator
from analytics.report import _build_timeseries
from tests.offline_market import SYMBOL, T0, VENUE

Row = dict[str, Any]


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def fill(seconds: float, side: str, qty: float, px: float, fee: float = 0.0) -> Row:
    return {
        "ts": at(seconds),
        "side": side,
        "qty": qty,
        "px": px,
        "fee": fee,
        "liquidity": "MAKER",
    }


def quote(
    seconds: float, bid: float, ask: float, *, bid_sz: float = 1.0, ask_sz: float = 1.0
) -> Row:
    return {"ts": at(seconds), "bid": bid, "ask": ask, "bid_sz": bid_sz, "ask_sz": ask_sz}


def aggregator(seconds: float) -> KPIAggregator:
    """Return the KPIs of a session that lasts ``seconds`` from T0."""

    return KPIAggregator(
        repo=None,
        run_uuid="run",
        symbol=SYMBOL,
        venue=VENUE,
        mode="replay",
        started_at=T0,
        ended_at=at(seconds),
        deterministic=True,
        global_seed=None,
        hazard_mode=None,
        config={},
        qmax=10.0,
        ttl_ms=0.0,
        refresh_ms=0,
        min_spread_ticks=1,
        max_spread_ticks=1,
    )


def pnl_of(fills: list[Row], quotes: list[Row], *, seconds: float = 3600.0) -> Row:
    return aggregator(seconds)._pnl_section(fills, quotes)


@pytest.mark.parametrize(
    ("fills", "realized", "net"),
    [
        # The mid ends at 110, the bid at 109 and the ask at 111.
        pytest.param([("BUY", 1, 100, 0.5)], -0.5, 9.5, id="open buy costs its fee"),
        pytest.param(
            # Average cost 105. Sell 1 at 120: +15. The other lot gains 5 at mid. Fees: 3.
            [("BUY", 1, 100, 1), ("BUY", 1, 110, 1), ("SELL", 1, 120, 1)],
            12,
            17,
            id="partial close uses the average cost",
        ),
        pytest.param(
            # Long 1 from 100 to 104: +4. Short 2 from 104, 1 bought back at 100: +4, 1 at mid: -6.
            [("BUY", 1, 100, 0), ("SELL", 3, 104, 0), ("BUY", 1, 100, 0)],
            8,
            2,
            id="a fill through zero opens at its own price",
        ),
    ],
)
def test_realized_pnl_is_the_profit_of_closed_quantity(
    fills: list[tuple[str, float, float, float]], realized: float, net: float
) -> None:
    rows = [fill(i, *values) for i, values in enumerate(fills)]
    pnl = pnl_of(rows, [quote(10, 109, 111)])
    assert pnl["pnl_net_mid"] == pytest.approx(net)
    assert pnl["pnl_realized"] == pytest.approx(realized)
    assert pnl["pnl_unrealized_mid"] == pytest.approx(net - realized)
    assert pnl["pnl_realized"] + pnl["pnl_unrealized_bidask"] == pytest.approx(
        pnl["pnl_net_bidask"]
    )
    assert _build_timeseries(rows)["realized"][-1] == pytest.approx(realized)


def test_cli_shows_a_zero_unrealized_pnl(capsys: pytest.CaptureFixture[str]) -> None:
    # Bought at 110, the mid. Selling at the bid would lose 1.
    mm_cli = importlib.import_module("scripts.mm_cli")
    mm_cli._render_kpi_summary({"pnl": pnl_of([fill(0, "BUY", 1, 110)], [quote(10, 109, 111)])})
    assert "realized=+0.00  unrealized=+0.00" in capsys.readouterr().out
