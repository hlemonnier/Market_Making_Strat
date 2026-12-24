"""Backtest on archive files, from the zip to the measured PnL.

Failure modes covered:
- trades keep the wrong aggressor, or files out of order move the clock back
- a damaged download is used
- markouts, PnL or time in the market differ from hand-computed values
- a backtest needs a database, or two runs differ without a seed in the environment
- an empty window fails with an unrelated error
"""

from __future__ import annotations

import hashlib
import importlib
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl
import pytest
from typer.testing import CliRunner

from core.config import get_app_config
from core.types import Fill, OrderSide
from data.binance import archive
from replay.backtest import Backtest, block_interval
from tests.offline_market import SYMBOL, T0, VENUE, make_order

backtest_archive = importlib.import_module("scripts.backtest_archive")
DAY = date(2024, 3, 12)
START, END = archive.day_bounds(DAY)
MS = int(START.timestamp() * 1000)


def _write(directory: Path, kind: str, header: str, rows: list[str]) -> Path:
    path = archive.archive_path(directory, kind, SYMBOL, DAY)
    with zipfile.ZipFile(path, "w") as file:
        file.writestr(path.with_suffix(".csv").name, "\n".join([header, *rows]) + "\n")
    return path


def _quotes(directory: Path, rows: list[str]) -> Path:
    header = (
        "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,"
        "transaction_time,event_time"
    )
    return _write(directory, "bookTicker", header, rows)


def _trades(directory: Path, rows: list[str]) -> Path:
    header = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"
    return _write(directory, "aggTrades", header, rows)


def test_archive_files_keep_the_order_of_the_exchange(tmp_path: Path) -> None:
    quotes = archive.read_quotes(
        _quotes(
            tmp_path,
            [f"2,101.0,2,101.1,1,{MS + 4},0", f"1,100.0,1,100.1,1,{MS + 5},0"],
        ),
        start=START,
        end=END,
    )
    assert quotes["bid"].to_list() == [100.0, 101.0]
    assert quotes["ts"].to_list() == [START + timedelta(milliseconds=5)] * 2

    trades = archive.read_trades(
        _trades(
            tmp_path,
            [f"1,100.0,0.5,1,1,{MS},true", f"2,100.1,0.5,2,2,{MS + 60_000},false"],
        ),
        start=START,
        end=START + timedelta(minutes=2),
    )
    assert trades["aggressor"].to_list() == ["S", "B"]
    late = archive.read_trades(
        archive.archive_path(tmp_path, "aggTrades", SYMBOL, DAY),
        start=START + timedelta(seconds=1),
        end=START + timedelta(minutes=1),
    )
    assert late.is_empty()


@pytest.mark.parametrize("damaged", [False, True])
def test_download_verifies_the_published_checksum(monkeypatch, tmp_path, damaged) -> None:
    content = b"archive"
    checksum = hashlib.sha256(b"other" if damaged else content).hexdigest()

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".CHECKSUM"):
            return httpx.Response(200, text=f"{checksum}  file.zip\n")
        assert request.url.path == (
            "/data/futures/um/daily/aggTrades/BTCUSDC/BTCUSDC-aggTrades-2024-03-12.zip"
        )
        return httpx.Response(200, content=content)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(serve), **kwargs)
    )
    if damaged:
        with pytest.raises(ValueError, match="Checksum"):
            archive.download("aggTrades", SYMBOL, DAY, tmp_path)
        assert not list(tmp_path.iterdir())
    else:
        assert archive.download("aggTrades", SYMBOL, DAY, tmp_path).read_bytes() == content


def test_summary_matches_hand_computed_values() -> None:
    seconds = [0, 10, 11, 15, 40, 1_000]
    mids = [100.0, 100.0, 99.0, 102.0, 101.0, 103.0]
    quotes = pl.DataFrame(
        {
            "ts": [T0 + timedelta(seconds=s) for s in seconds],
            "bid": [mid - 0.5 for mid in mids],
            "ask": [mid + 0.5 for mid in mids],
        }
    )
    ts = T0 + timedelta(seconds=10)
    order = make_order("o", OrderSide.BUY, 2.0, 99.0)
    order.mark_working(T0)
    order.mark_filled(2.0, T0 + timedelta(seconds=100))
    fill = Fill("o", SYMBOL, VENUE, OrderSide.BUY, 99.0, 2.0, 0.1, "maker", ts, ts)
    summary = Backtest(quotes=quotes, fills=[fill], orders={"o": order}).summary()

    fee_bps = 0.1 / 198 * 1e4
    assert summary["markout_1s_bps"] == pytest.approx(0 - fee_bps)
    assert summary["markout_5s_bps"] == pytest.approx(3 / 99 * 1e4 - fee_bps)
    assert summary["markout_30s_bps"] == pytest.approx(2 / 99 * 1e4 - fee_bps)
    assert summary["pnl_net"] == pytest.approx(2 * (103 - 99) - 0.1)
    assert summary["drawdown_max"] == pytest.approx(2 * (101 - 102))
    assert summary["pnl_blocks"] == pytest.approx([2 * (101 - 99) - 0.1, 2 * (103 - 101)])
    assert summary["quoted_share"] == pytest.approx(100 / 1_000 / 2)  # One side out of two.


def test_block_interval_contains_the_total_of_equal_blocks() -> None:
    assert block_interval([2.0] * 6) == (12.0, 12.0)
    low, high = block_interval([-1.0, 1.0] * 50)
    assert low < 0 < high


def test_backtest_runs_offline_and_repeats(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GLOBAL_SEED", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_app_config.cache_clear()
    quotes, trades = [], []
    for i in range(1_200):  # Two minutes, with a sale through our bid every ten seconds.
        price = 70_000.0
        time = MS + 100 * i
        quotes.append(f"{i},{price:.1f},{1 + i % 3},{price + 0.1:.1f},{1 + i % 2},{time},0")
        if i % 100 == 99:
            trades.append(f"{i},{price - 40:.1f},0.01,{i},{i},{time},true")
    _quotes(tmp_path, quotes)
    _trades(tmp_path, trades)
    args = ["--day", DAY.isoformat(), "--hours", "0.1", "--archive", str(tmp_path)]
    try:
        first, second = (CliRunner().invoke(backtest_archive.app, args) for _ in range(2))
        narrow = CliRunner().invoke(
            backtest_archive.app, [*args, "--set", "quote.size_base=0", "--set", "risk.qmax=0"]
        )
        empty = CliRunner().invoke(backtest_archive.app, [*args, "--start", "5"])
    finally:
        get_app_config.cache_clear()
    assert "no quotes" in str(empty.exception)
    assert first.exit_code == 0, first.output
    assert first.output == second.output
    summary = json.loads(first.output)
    assert summary["seed"] == 0
    assert summary["fills"] > 0
    assert summary["maker_share"] == 1.0
    assert json.loads(narrow.output)["fills"] == 0
