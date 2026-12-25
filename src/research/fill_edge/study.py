"""Train the fill model, then replay quoters that use it on many days."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl

from data.binance.archive import ARCHIVE_URL
from research.fill_edge.data import DAY_MS, MarketDay, load_day
from research.fill_edge.features import TRADE_SCALE, Block, Features, is_published
from research.fill_edge.model import Ridge
from research.fill_edge.simulator import (
    HORIZONS_MS,
    OFF,
    QUOTE,
    TRADES_ONLY,
    Quoter,
    gate,
    gross_pnl,
    markouts,
    simulate,
)

SISTER = {
    "BTCUSDC": "BTCUSDT",
    "BTCUSDT": "BTCUSDC",
    "ETHUSDC": "ETHUSDT",
    "SOLUSDC": "SOLUSDT",
}
LOT = {"BTCUSDC": 0.004, "BTCUSDT": 0.004, "ETHUSDC": 0.08, "SOLUSDC": 2.0}
TARGET_MS = 5_000
TARGET_CLIP_BPS = 25.0
FILLS_PER_DAY = 100_000
WARMUP_MS = 1_000
WARMUP_AFTER_HOLE_MS = 60_000


def days_between(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


TRAIN = days_between(date(2024, 1, 22), date(2024, 2, 11))
VALIDATION = days_between(date(2024, 2, 12), date(2024, 2, 25))
# The first backtest of this repository used these four Tuesdays.
USED = {date(2024, 3, day) for day in (5, 12, 19, 26)}
# On 2024-02-28 and 03-08 the archive has no quotes for 43 and 87 minutes while trades go on. Both
# days stay in: a replay fills almost nothing there, and dropping them removes real losses of the
# hours before.
HELD_OUT = [d for d in days_between(date(2024, 2, 26), date(2024, 3, 30)) if d not in USED]


@dataclass(frozen=True, slots=True)
class Setting:
    """A quoter and the rule that opens it. ``start_bps`` is None to quote all the time."""

    start_bps: float | None
    queue_share: float = 1.0
    reduce_bps: float = 0.4  # how far below ``start_bps`` a side may still close a position
    trained_at: float = 1.0  # queue share of the fills the model learned from
    published: bool = False  # only the features M5 already had
    even_cancels: bool = False
    latency_ms: int = 12
    max_lots: float = 10.0
    opposite_gap: int = 1
    distance_bps: float | None = None
    step_ms: int = 10

    def quoter(self, lot: float) -> Quoter:
        return Quoter(
            lot=lot,
            queue_share=self.queue_share,
            even_cancels=self.even_cancels,
            latency_ms=self.latency_ms,
            max_lots=self.max_lots,
            opposite_gap=self.opposite_gap,
            distance_bps=self.distance_bps,
            step_ms=self.step_ms,
        )

    def model_key(self) -> tuple[Any, ...]:
        latency = 1 if self.latency_ms == 1 else 12
        return self.trained_at, self.published, latency, self.distance_bps, self.step_ms


def signal_times(step_ms: int) -> np.ndarray:
    return np.arange(step_ms, DAY_MS, step_ms, dtype=np.int64)


def has_quotes(day: MarketDay, when: np.ndarray) -> np.ndarray:
    """False in a hole of the recording and just after it."""

    clear = np.ones(len(when), dtype=bool)
    for start, end in day.holes:
        clear &= (when < start) | (when >= end + WARMUP_AFTER_HOLE_MS)
    return clear


def always_open(day: MarketDay, step_ms: int) -> np.ndarray:
    return np.where(has_quotes(day, signal_times(step_ms)), QUOTE, OFF).astype(np.int8)


def load_pair(
    market: str, day: date, directory: Path, base_url: str
) -> tuple[MarketDay, MarketDay]:
    """The market and its sister contract. Quotes of the USDT contracts are thinned."""

    own, sister = (
        load_day(symbol, day, directory, thin=symbol.endswith("USDT"), base_url=base_url)
        for symbol in (market, SISTER[market])
    )
    return own, sister


def training_fills(
    market: str, day: date, setting: Setting, directory: Path, base_url: str
) -> dict[str, np.ndarray]:
    """Fills of a quoter that never stops, with the state of the market when it could last cancel."""

    own, sister = load_pair(market, day, directory, base_url)
    features = Features(own, sister, TRADE_SCALE[market], TRADE_SCALE[SISTER[market]])
    always = always_open(own, setting.step_ms)
    quoter = Setting(
        start_bps=None,
        queue_share=setting.trained_at,
        latency_ms=setting.model_key()[2],
        max_lots=1e9,
        distance_bps=setting.distance_bps,
        step_ms=setting.step_ms,
    ).quoter(LOT[market])
    fills = simulate(own, always, always, quoter)
    size = fills["quantity"].copy()
    if len(size) > FILLS_PER_DAY:
        rng = np.random.default_rng(0)
        kept = np.sort(rng.choice(len(size), FILLS_PER_DAY, replace=False))
        fills = {name: values[kept] for name, values in fills.items()}
        size = fills["quantity"] * len(size) / FILLS_PER_DAY
    value = np.clip(markouts(own, fills)[TARGET_MS], -TARGET_CLIP_BPS, TARGET_CLIP_BPS)
    last_cancel = fills["ms"].astype(np.int64) - quoter.latency_ms - 1
    when = np.maximum(last_cancel // setting.step_ms * setting.step_ms, setting.step_ms)
    block = features.at(when)
    buys = fills["side"] > 0
    state = np.where(buys[:, None], block.seen_from(1), block.seen_from(-1))
    known = when >= features.start_ms
    return {
        "features": state[known],
        "value": value[known],
        "size": size[known],
        "names": np.array(features.names),
    }


def train(
    market: str,
    setting: Setting,
    directory: Path,
    *,
    days: Iterable[date] = TRAIN,
    base_url: str = ARCHIVE_URL,
    workers: int = 1,
) -> Ridge:
    jobs = [(market, day, setting, directory, base_url) for day in days]
    with _pool(workers) as pool:
        fills = list(pool.map(training_fills, *zip(*jobs)))
    names = fills[0]["names"]
    columns = np.array([is_published(str(n)) for n in names]) if setting.published else None
    return Ridge.fit(
        np.concatenate([f["features"] for f in fills]),
        np.concatenate([f["value"] for f in fills]),
        np.concatenate([f["size"] for f in fills]),
        columns=columns,
    )


def fill_values(
    features: Features, models: dict[Any, Ridge], step_ms: int
) -> dict[Any, tuple[np.ndarray, np.ndarray]]:
    """Predicted value of a fill at the bid and at the ask, at every signal of a day."""

    times = signal_times(step_ms)
    values = {
        key: (np.full(len(times), -99.0, np.float32), np.full(len(times), -99.0, np.float32))
        for key in models
    }
    hour = 3_600_000 // step_ms
    for start in range(0, len(times), hour):
        chunk = slice(start, start + hour)
        block: Block = features.at(times[chunk])
        ready = times[chunk] >= features.start_ms + WARMUP_MS
        ready &= has_quotes(features.own.day, times[chunk])
        for key, model in models.items():
            for side, predicted in enumerate(model.predict_both_sides(block)):
                values[key][side][chunk] = np.where(ready, predicted, -99.0)
    return values


def replay_day(
    market: str,
    day: date,
    settings: list[Setting],
    models: dict[Any, Ridge],
    directory: Path,
    base_url: str,
) -> list[dict[str, Any]]:
    """One row per setting: traded notional, gross PnL and value of the fills after each horizon."""

    own, sister = load_pair(market, day, directory, base_url)
    features = Features(own, sister, TRADE_SCALE[market], TRADE_SCALE[SISTER[market]])
    rows = []
    for step_ms in sorted({s.step_ms for s in settings}):
        group = [s for s in settings if s.step_ms == step_ms]
        needed = {s.model_key(): models[s.model_key()] for s in group if s.start_bps is not None}
        values = fill_values(features, needed, step_ms)
        for setting in group:
            if setting.start_bps is None:
                always = always_open(own, step_ms)
                gates = always, always
            else:
                start = setting.start_bps
                bid, ask = (
                    gate(value, start, start - 0.1, start - setting.reduce_bps)
                    for value in values[setting.model_key()]
                )
                gates = bid, ask
            fills = simulate(own, *gates, setting.quoter(LOT[market]))
            gross, notional = gross_pnl(own, fills, LOT[market])
            usd = fills["quantity"] * fills["price"] * own.tick * LOT[market]
            held = markouts(own, fills)
            rows.append(
                {
                    "market": market,
                    "day": day,
                    **asdict(setting),
                    "fills": len(usd),
                    "notional_usd": notional,
                    "gross_usd": gross,
                    # A markout beyond 100 bps is a hole in the data.
                    **{
                        f"held_{h}ms_usd": float(np.sum(np.clip(held[h], -100, 100) * usd)) / 1e4
                        for h in HORIZONS_MS
                    },
                }
            )
    return rows


def replay(
    market: str,
    days: Iterable[date],
    settings: list[Setting],
    models: dict[Any, Ridge],
    directory: Path,
    *,
    base_url: str = ARCHIVE_URL,
    workers: int = 1,
) -> pl.DataFrame:
    jobs = [(market, day, settings, models, directory, base_url) for day in days]
    with _pool(workers) as pool:
        return pl.DataFrame([row for rows in pool.map(replay_day, *zip(*jobs)) for row in rows])


def summarise(rows: pl.DataFrame, fee_bps: float, *, seed: int = 0) -> pl.DataFrame:
    """USD a day after the fee and break-even fee of each setting, with intervals over days.

    ``pnl`` marks the last position of the day at mid. ``held`` values each fill 60 s after it,
    which leaves out what the position gains or loses later by chance.
    """

    names = [field for field in Setting.__dataclass_fields__]
    rng = np.random.default_rng(seed)
    out = []
    for key, group in rows.group_by(["market", *names], maintain_order=True):
        notional = group["notional_usd"].to_numpy()
        draws = rng.integers(0, len(notional), (10_000, len(notional)))
        row: dict[str, Any] = dict(zip(["market", *names], key))
        row |= {"days": len(notional), "fills_day": group["fills"].mean()}
        row["notional_day"] = float(notional.mean())
        for name, column in (("pnl", "gross_usd"), ("held", f"held_{HORIZONS_MS[-1]}ms_usd")):
            gross = group[column].to_numpy()
            traded = np.maximum(notional[draws].sum(1), 1e-9)
            even = 1e4 * gross[draws].sum(1) / traded
            row[f"{name}_usd_day"] = float(np.mean(gross - fee_bps * notional / 1e4))
            row[f"{name}_break_even_bps"] = 1e4 * float(gross.sum() / max(notional.sum(), 1e-9))
            row[f"{name}_low"], row[f"{name}_high"] = np.quantile(even, [0.025, 0.975]).tolist()
        out.append(row)
    return pl.DataFrame(out)


def _pool(workers: int) -> ProcessPoolExecutor:
    # The default start method of Linux can hang once polars has been used in the parent.
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


__all__ = [
    "HELD_OUT",
    "TRADES_ONLY",
    "TRAIN",
    "VALIDATION",
    "Setting",
    "replay",
    "summarise",
    "train",
]
