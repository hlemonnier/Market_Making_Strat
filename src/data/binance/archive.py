"""Best quotes and trades from Binance's public archive, https://data.binance.vision.

The archive holds one file per symbol, day and kind of data. For USD-M futures it has best
quotes (``bookTicker``) from 2023-05-16 to 2024-03-30 and trades (``aggTrades``) up to
yesterday. For Spot it has trades but no quotes, so a strategy cannot be replayed on it.
"""

from __future__ import annotations

import hashlib
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

import httpx
import polars as pl

ARCHIVE_URL = "https://data.binance.vision"
MARKET = "futures/um"

Row = Mapping[str, Any]


def archive_path(directory: Path, kind: str, symbol: str, day: date) -> Path:
    return directory / f"{symbol}-{kind}-{day.isoformat()}.zip"


def download(
    kind: str, symbol: str, day: date, directory: Path, *, base_url: str = ARCHIVE_URL
) -> Path:
    """Fetch one archive file unless it is already there, and verify its published checksum."""

    path = archive_path(directory, kind, symbol, day)
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/data/{MARKET}/daily/{kind}/{symbol}/{path.name}"
    partial = path.with_suffix(".part")
    digest = hashlib.sha256()
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        expected = client.get(f"{url}.CHECKSUM").raise_for_status().text.split()[0]
        with client.stream("GET", url) as response, partial.open("wb") as fh:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                digest.update(chunk)
                fh.write(chunk)
    if digest.hexdigest() != expected:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {url}")
    partial.rename(path)
    return path


def read_quotes(path: Path, *, start: datetime, end: datetime) -> pl.DataFrame:
    """Return the best quotes from ``start`` to ``end`` in the order of the exchange."""

    frame = _read(path, "transaction_time", start, end).sort("update_id")
    return frame.select(
        # A few files are not in order. The clock of the exchange must never go back.
        ts=pl.from_epoch(pl.col("transaction_time").cum_max(), time_unit="ms"),
        bid=pl.col("best_bid_price").cast(pl.Float64),
        bid_sz=pl.col("best_bid_qty").cast(pl.Float64),
        ask=pl.col("best_ask_price").cast(pl.Float64),
        ask_sz=pl.col("best_ask_qty").cast(pl.Float64),
    ).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))


def read_trades(path: Path, *, start: datetime, end: datetime) -> pl.DataFrame:
    frame = _read(path, "transact_time", start, end).sort("agg_trade_id")
    return frame.select(
        ts=pl.from_epoch(pl.col("transact_time").cum_max(), time_unit="ms"),
        px=pl.col("price").cast(pl.Float64),
        sz=pl.col("quantity").cast(pl.Float64),
        # When the buyer was the maker, the seller took liquidity.
        aggressor=pl.when(pl.col("is_buyer_maker")).then(pl.lit("S")).otherwise(pl.lit("B")),
        trade_id=pl.col("agg_trade_id"),
    ).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))


def _read(path: Path, time_column: str, start: datetime, end: datetime) -> pl.DataFrame:
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as fh:
        frame = pl.read_csv(fh.read())
    first, last = (int(ts.timestamp() * 1000) for ts in (start, end))
    return frame.filter(pl.col(time_column).is_between(first, last, closed="left"))


def day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return start, start + timedelta(days=1)


class ArchiveRepository:
    """Serve archive data to the replayer. It has no depth, so only the L1 engine can use it."""

    def __init__(self, *, quotes: pl.DataFrame, trades: pl.DataFrame) -> None:
        self.quotes = quotes
        self.trades = trades

    async def get_last_snapshot_before(self, symbol: str, ts: datetime | None) -> Row | None:
        return None

    async def iter_l2_diffs_from_u(
        self, symbol: str, u_min: int, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Row]:
        no_depth: tuple[Row, ...] = ()
        for row in no_depth:
            yield row

    async def iter_trades(
        self, symbol: str, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Row]:
        for row in self.trades.iter_rows(named=True):
            yield row

    async def iter_bbo(
        self, symbol: str, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Row]:
        for row in self.quotes.iter_rows(named=True):
            yield row

    async def register_run(self, **_: Any) -> int:
        raise NotImplementedError("Archive replays are not stored")

    async def complete_run(self, *_: Any, **__: Any) -> None:
        raise NotImplementedError("Archive replays are not stored")


__all__ = [
    "ARCHIVE_URL",
    "ArchiveRepository",
    "archive_path",
    "day_bounds",
    "download",
    "read_quotes",
    "read_trades",
]
