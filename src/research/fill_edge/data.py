"""One market day of best quotes and trades, as compact arrays."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from data.binance.archive import ARCHIVE_URL, archive_path, day_bounds, download

DAY_MS = 86_400_000
TICK = {
    "BTCUSDC": 0.1,
    "BTCUSDT": 0.1,
    "ETHUSDC": 0.01,
    "ETHUSDT": 0.01,
    "SOLUSDC": 0.001,
    "SOLUSDT": 0.001,
}
SOL_TICK_CHANGE = date(2024, 10, 14)  # at 06:30 UTC, from 0.001 to 0.01


def tick_size(symbol: str, day: date) -> float:
    return 0.01 if symbol.startswith("SOL") and day > SOL_TICK_CHANGE else TICK[symbol]


@dataclass(slots=True)
class MarketDay:
    """Times are ms since midnight UTC, prices are in ticks, ``side`` is +1 when a buyer took."""

    quote_ms: np.ndarray
    bid: np.ndarray
    bid_size: np.ndarray
    ask: np.ndarray
    ask_size: np.ndarray
    trade_ms: np.ndarray
    price: np.ndarray
    size: np.ndarray
    side: np.ndarray
    tick: float
    # Times without quotes, as rows of (start, end). Nothing is quoted then.
    holes: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.int64))

    def mid(self, when: np.ndarray, *, before: bool = False) -> np.ndarray:
        """Mid price in ticks at each time, or just before it."""

        index = np.searchsorted(self.quote_ms, when, side="left" if before else "right") - 1
        index = np.clip(index, 0, len(self.quote_ms) - 1)
        return 0.5 * (self.bid[index].astype(np.float64) + self.ask[index])


def load_day(
    symbol: str, day: date, directory: Path, *, thin: bool, base_url: str = ARCHIVE_URL
) -> MarketDay:
    """Read a day, from the archive the first time and from a compact copy after that.

    ``thin`` keeps every quote that changes a price and the last one of every 10 ms. The USDT
    contracts publish up to 40 million quotes a day, too many to replay on a small machine.
    """

    path = directory / f"{symbol}_{day.isoformat()}.npz"
    if not path.exists():
        for kind in ("bookTicker", "trades"):
            download(kind, symbol, day, directory, base_url=base_url)
        tick = tick_size(symbol, day)
        quotes = _scan(archive_path(directory, "bookTicker", symbol, day))
        columns = quote_columns(quotes, day, tick, thin=thin)
        del quotes  # several GB
        trades = _scan(archive_path(directory, "trades", symbol, day))
        save_day(path, {**columns, **trade_columns(trades, day, tick)})
        for kind in ("bookTicker", "trades"):
            archive_path(directory, kind, symbol, day).unlink()
    with np.load(path) as arrays:
        return MarketDay(
            **{name: arrays[name] for name in arrays.files}, tick=tick_size(symbol, day)
        )


def save_day(path: Path, columns: dict[str, np.ndarray]) -> None:
    """Write the compact copy that ``load_day`` reads."""

    compact = {
        name: values.astype(np.int32) if values.dtype.kind == "i" else values
        for name, values in columns.items()
    }
    partial = path.with_suffix(".tmp.npz")
    save: Any = np.savez  # its stub reads keyword arrays as ``allow_pickle``
    save(partial, **compact)
    partial.replace(path)


def _scan(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as fh:
        return pl.read_csv(fh.read())


def _clock(times: pl.Series, day: date) -> np.ndarray:
    """Exchange time since midnight. A few files are not in order: the clock never goes back."""

    midnight = int(day_bounds(day)[0].timestamp() * 1000)
    return np.maximum.accumulate(times.to_numpy()).astype(np.int64) - midnight


def _ticks(prices: pl.Series, tick: float) -> np.ndarray:
    return np.round(prices.cast(pl.Float64).to_numpy() / tick).astype(np.int64)


def quote_columns(
    frame: pl.DataFrame, day: date, tick: float, *, thin: bool
) -> dict[str, np.ndarray]:
    frame = frame.sort("update_id")
    ms = _clock(frame["transaction_time"], day)
    bid, ask = (_ticks(frame[f"best_{side}_price"], tick) for side in ("bid", "ask"))
    bid_size, ask_size = (
        np.round(frame[f"best_{side}_qty"].cast(pl.Float64).to_numpy(), 3)
        for side in ("bid", "ask")
    )
    keep = np.ones(len(ms), dtype=bool)
    moved = (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])
    if thin:
        keep[:-1] = ms[1:] // 10 != ms[:-1] // 10
        keep[1:] |= moved
        keep[0] = True
    else:
        resized = (bid_size[1:] != bid_size[:-1]) | (ask_size[1:] != ask_size[:-1])
        keep[1:] = moved | resized
    keep &= (bid > 0) & (ask > bid) & (ms >= 0) & (ms < DAY_MS)
    return {
        "quote_ms": ms[keep],
        "bid": bid[keep],
        "bid_size": bid_size[keep],
        "ask": ask[keep],
        "ask_size": ask_size[keep],
    }


def trade_columns(frame: pl.DataFrame, day: date, tick: float) -> dict[str, np.ndarray]:
    """Individual trades. ``aggTrades`` cannot replace them: an aggregate groups up to 100 ms of
    fills and carries the time of the first, so it shows volume before it traded."""

    frame = frame.sort("id")
    ms, price = _clock(frame["time"], day), _ticks(frame["price"], tick)
    side = np.where(frame["is_buyer_maker"].to_numpy(), -1, 1)
    size = frame["qty"].cast(pl.Float64).to_numpy()
    keep = (ms >= 0) & (ms < DAY_MS)
    ms, price, side, size = ms[keep], price[keep], side[keep], size[keep]
    # Prints of one ms at one price and side act on a queue as one trade.
    first = np.ones(len(ms), dtype=bool)
    first[1:] = (ms[1:] != ms[:-1]) | (price[1:] != price[:-1]) | (side[1:] != side[:-1])
    start = np.flatnonzero(first)
    return {
        "trade_ms": ms[start],
        "price": price[start],
        "size": np.round(np.add.reduceat(size, start), 3),
        "side": side[start],
    }
