"""Turn a day recorded by ``data.binance.live_quotes`` into the compact files of the study."""

from __future__ import annotations

import io
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from research.fill_edge.data import DAY_MS, quote_columns, save_day, tick_size, trade_columns

# A connection with no message at all for this long is a hole, even if it looks open.
MAX_SILENCE_MS = 10_000
# A shorter gap is the time between two messages, at midnight or between two runs.
MIN_HOLE_MS = 500
DATA = pl.Struct(
    {
        "e": pl.String,
        "s": pl.String,
        "T": pl.Int64,
        "u": pl.Int64,
        "b": pl.String,
        "B": pl.String,
        "a": pl.String,
        "A": pl.String,
        "t": pl.Int64,
        "p": pl.String,
        "q": pl.String,
        "X": pl.String,
        "m": pl.Boolean,
    }
)
LINE: dict[str, Any] = {"r": pl.Int64, "note": pl.String, "m": pl.Struct({"data": DATA})}
NUMBERS = ("b", "B", "a", "A", "p", "q")
UPDATE = {name: pl.Float64 if name in NUMBERS else kind for name, kind in DATA.to_schema().items()}


def convert_day(symbols: Sequence[str], day: date, recorded: Path, directory: Path) -> pl.DataFrame:
    """Write what ``load_day`` reads for each symbol. Return what is missing from the recording."""

    updates, gaps = read_public_feed(recorded, day)
    directory.mkdir(parents=True, exist_ok=True)
    report = []
    for symbol in symbols:
        own = updates.filter(pl.col("s") == symbol)
        quotes = (
            own.filter(pl.col("e") == "bookTicker")
            .unique("u")
            .select(
                update_id="u",
                transaction_time="T",
                best_bid_price="b",
                best_bid_qty="B",
                best_ask_price="a",
                best_ask_qty="A",
            )
        )
        trades = (
            own.filter(pl.col("e") == "trade")
            .unique("t")
            .select(id="t", time="T", price="p", qty="q", is_buyer_maker="m", kind="X")
        )
        usable = False
        if len(quotes) and len(trades):
            tick = tick_size(symbol, day)
            columns = quote_columns(quotes, day, tick, thin=symbol.endswith("USDT"))
            # The other kinds do not trade against the visible queue.
            columns |= trade_columns(trades.filter(pl.col("kind") == "MARKET"), day, tick)
            usable = bool(len(columns["quote_ms"]) and len(columns["trade_ms"]))
            if usable:
                save_day(directory / f"{symbol}_{day.isoformat()}.npz", {**columns, "holes": gaps})
        ids = trades["id"].sort()
        report.append(
            {
                "symbol": symbol,
                "usable": usable,
                "day": day,
                "quotes": len(quotes),
                "trades": len(trades),
                "missing_trades": ids[-1] - ids[0] + 1 - len(ids) if len(ids) else 0,
                "holes": len(gaps),
                "hole_seconds": float((gaps[:, 1] - gaps[:, 0]).sum()) / 1e3,
            }
        )
    return pl.DataFrame(report)


def _read_file(path: Path) -> pl.DataFrame:
    """The complete lines of a file, also when the recorder was killed while writing it."""

    text = zlib.decompressobj(wbits=31).decompress(path.read_bytes())
    lines = pl.read_ndjson(io.BytesIO(text[: text.rfind(b"\n") + 1]), schema=LINE)
    return lines.unnest("m").unnest("data").with_columns(pl.col(NUMBERS).cast(pl.Float64))


def read_public_feed(directory: Path, day: date) -> tuple[pl.DataFrame, np.ndarray]:
    """Quotes and trades of a day without duplicates, and the holes as (start, end) in ms.

    Several runs can cover the same moment. A hole is a time when none of them was connected.
    """

    midnight = (day - date(1970, 1, 1)).days * DAY_MS
    folder = directory / "public"
    paths = sorted((folder / day.isoformat()).glob("*.jsonl.gz"))
    # Messages on their way at midnight are at the start of the next folder.
    # More than one hourly run can straddle midnight. Read the first chunk from
    # each, including runs started before 23:00, then deduplicate by exchange ID.
    tomorrow = folder / (day + timedelta(days=1)).isoformat()
    first_chunks: dict[str, Path] = {}
    for path in sorted(tomorrow.glob(f"{day:%Y%m%d}T*.jsonl.gz")):
        first_chunks.setdefault(path.name[:22], path)
    paths.extend(first_chunks.values())
    runs: dict[str, list[pl.DataFrame]] = {}
    for path in paths:
        runs.setdefault(path.name[:22], []).append(_read_file(path))
    updates, connected = [pl.DataFrame(schema=UPDATE)], []
    for files in runs.values():
        run = pl.concat(files).with_columns(connection=pl.col("note").is_not_null().cum_sum())
        run = run.filter(pl.col("note").is_null())
        updates.append(run.select(UPDATE.keys()))
        silent = pl.col("T") - pl.col("T").shift() > MAX_SILENCE_MS
        spells = run.with_columns(spell=silent.fill_null(False).cum_sum().over("connection"))
        spans = spells.group_by("connection", "spell").agg(
            start=pl.col("T").min(), end=pl.col("T").max()
        )
        connected.append(spans.select("start", "end").to_numpy())
    frame = pl.concat(updates).filter(pl.col("T").is_between(midnight, midnight + DAY_MS - 1))
    spans = np.concatenate([np.empty((0, 2), np.int64), *connected]) - midnight
    return frame, holes(spans)


def holes(connected: np.ndarray) -> np.ndarray:
    """What a day has left once the (start, end) spans in ``connected`` are taken out."""

    found = []
    covered = 0
    for start, end in sorted(connected.tolist()):
        if start - covered >= MIN_HOLE_MS:
            found.append((covered, min(start, DAY_MS)))
        covered = max(covered, end)
        if covered >= DAY_MS:
            break
    if DAY_MS - covered >= MIN_HOLE_MS:
        found.append((covered, DAY_MS))
    return np.array(found, dtype=np.int64).reshape(-1, 2)
