"""KPI values must match figures worked out by hand.

Failure modes covered:
- realised PnL is the cash balance, so an open buy looks like a loss of its full price
- the CLI shows the bid/ask figure when the unrealised PnL at mid is exactly zero
- a loss on an open position is missing from the drawdown until the next fill
- the mean inventory depends on the number of fills instead of the time it was held
- two sessions with the same PnL get the same sharpe_like, whatever they risked
- order flow ignores price moves, so steady buying averages out to nothing
- the realised volatility falls when the venue sends more quotes per second
- the report charts how long filled orders lived as their time to fill
"""

from __future__ import annotations

import importlib
import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from analytics import KPIAggregator
from analytics.report import _build_timeseries
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository

Row = dict[str, Any]
RUN = "00000000-0000-0000-0000-000000000001"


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


def aggregator(seconds: float, repo: MemoryRepository | None = None) -> KPIAggregator:
    """Return the KPIs of a session that lasts ``seconds`` from T0."""

    return KPIAggregator(
        repo=repo,
        run_uuid=RUN,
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


@pytest.mark.parametrize(
    ("fills", "mids", "drawdown"),
    [
        pytest.param(
            # The gain falls from 20 to 5 while the position is open, then reaches 30.
            [(0, "BUY", 1, 100), (50, "SELL", 1, 130)],
            [(0, 100), (10, 120), (20, 105), (40, 130)],
            -15,
            id="open position",
        ),
        pytest.param(
            # The market falls through a bid at 98. The old mid would show a gain of 2.
            [(10, "BUY", 1, 98)],
            [(0, 100), (10, 95)],
            -3,
            id="fill at the instant of a quote",
        ),
    ],
)
def test_drawdown_follows_the_quotes(
    fills: list[tuple[float, str, float, float]],
    mids: list[tuple[float, float]],
    drawdown: float,
) -> None:
    quotes = [quote(ts, mid - 1, mid + 1) for ts, mid in mids]
    assert pnl_of([fill(*row) for row in fills], quotes)["drawdown_max"] == drawdown


def test_inventory_is_averaged_over_time() -> None:
    # Long 2 for 900 s of 3600: the mean is 0.5 and the mean square 1.
    pnl = pnl_of([fill(600, "BUY", 2, 100), fill(1500, "SELL", 2, 100)], [quote(0, 99, 101)])
    assert pnl["inventory_mean"] == pytest.approx(0.5)
    assert pnl["inventory_stdev"] == pytest.approx(0.75**0.5)
    assert pnl["inventory_max_abs"] == 2


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # Mean 2, sample variance 10/9 of the squared distance to it (1, then 11 squared).
        pytest.param([3, 1] * 5, 2 / (10 / 9) ** 0.5, id="calm"),
        pytest.param([13, -9] * 5, 2 / 11 / (10 / 9) ** 0.5, id="same PnL, wider swings"),
        pytest.param([3, 1] * 4, None, id="too short"),
        pytest.param([0] * 10, None, id="no variance"),
    ],
)
def test_sharpe_like_compares_pnl_with_its_swings(
    changes: list[float], expected: float | None
) -> None:
    mid = 100.0
    quotes = [quote(0, mid - 1, mid + 1)]
    for minute, change in enumerate(changes):
        mid += change
        quotes.append(quote(60 * minute + 30, mid - 1, mid + 1))
    pnl = pnl_of([fill(0, "BUY", 1, 100)], quotes, seconds=60 * len(changes))
    assert pnl["pnl_net_mid"] == pytest.approx(sum(changes))
    assert pnl["sharpe_like"] == (None if expected is None else pytest.approx(expected))


@pytest.mark.parametrize(
    ("after", "flow"),
    [
        # The quote before is 5 at 100 and 7 at 102.
        pytest.param((101, 2, 102, 4), 2 + 3, id="higher bid, smaller ask"),
        pytest.param((100, 6, 103, 9), 1 + 7, id="larger bid, higher ask"),
        pytest.param((99, 2, 101, 9), -5 - 9, id="lower bid, lower ask"),
    ],
)
def test_ofi_counts_the_quantity_behind_each_price_move(
    after: tuple[float, float, float, float], flow: float
) -> None:
    bid, bid_sz, ask, ask_sz = after
    rows = [
        quote(0, 100, 102, bid_sz=5, ask_sz=7),
        quote(1, bid, ask, bid_sz=bid_sz, ask_sz=ask_sz),
    ]
    assert aggregator(60)._market_section(rows, {})["ofi_mean"] == flow


@pytest.mark.parametrize("per_second", [1, 10])
def test_realized_volatility_does_not_depend_on_the_quote_rate(per_second: int) -> None:
    # The mid moves by 1% every other second: 4 squared log returns over 8 s.
    count = 8 * per_second
    mids = [101 if i // per_second % 4 in (1, 2) else 100 for i in range(count + 1)]
    rows = [quote(i / per_second, mid - 1, mid + 1) for i, mid in enumerate(mids)]
    market = aggregator(60)._market_section(rows, {})
    assert market["mid_sigma_realized"] == pytest.approx(math.log(1.01) * (4 / 8) ** 0.5)


@pytest.mark.asyncio
async def test_report_charts_the_time_to_first_fill(tmp_path: Path) -> None:
    # Submitted at 2 s, filled in part at 2.1 and 3 s, gone at 3.8 s. The other never fills.
    repo = MemoryRepository()
    for name in ("filled", "idle"):
        repo.orders[name] = {"id": name, "run_id": RUN, "ts_submit": at(2)}
    for ts in (2.1, 3):
        repo.fills.append({**fill(ts, "BUY", 1, 100), "order_id": "filled", "run_id": RUN})
    repo.exposures.append({"run_id": RUN, "time_exposed": 1.8, "fills_cnt": 2})

    await aggregator(60, repo).compute(tmp_path)
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    chart = re.search(r"ttfSamples = (.*);", page)
    assert chart is not None
    assert json.loads(chart[1]) == [0.1]
