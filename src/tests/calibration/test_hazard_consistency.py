"""The queue model must see the features it was fitted on.

Failure modes covered:
- distance is measured from the best quote in training but from the mid in the engine
- volatility is per step in training but per square-root second in the engine
- a calibration window that starts after the snapshot loses the diffs in between
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from calibration.dataset_builder import HazardDatasetBuilder
from calibration.hazard_fit import HazardFitter
from core.config import Settings
from core.types import OrderSide
from simulator.book import OrderBook
from simulator.queue_model.hazard import HazardQueueModel
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository, make_order, record_market

DT_MS = 100


def _builder(repo: MemoryRepository, settings: Settings) -> HazardDatasetBuilder:
    return HazardDatasetBuilder(
        settings=settings,
        repo=repo,  # type: ignore[arg-type]
        dt_ms=DT_MS,
        deltas=[0, 2],
        size_profiles={"small": 0.2},
    )


@pytest.mark.asyncio
async def test_calibration_window_may_start_long_after_the_snapshot() -> None:
    repo = MemoryRepository()
    record_market(repo, seconds=30)
    start = T0 + timedelta(seconds=20)
    builder = _builder(repo, Settings.load(VENUE, symbol=SYMBOL))
    dataset = await builder.build(SYMBOL, start=start, end=start + timedelta(seconds=5))
    assert dataset.samples[0].ts == start
    assert dataset.samples[0].spread_ticks == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_training_and_engine_features_match() -> None:
    repo = MemoryRepository()
    record_market(repo, seconds=30)
    settings = Settings.load(VENUE, symbol=SYMBOL)
    dataset = await _builder(repo, settings).build(SYMBOL, start=T0, end=T0 + timedelta(seconds=20))

    model = HazardQueueModel(
        symbol=SYMBOL,
        tick_size=0.01,
        lot_size=0.0001,
        dt_seconds=DT_MS / 1000,
        config={"ema_half_life_s": settings.paper["hazard"]["ema_half_life_s"]},
    )
    book = OrderBook(symbol=SYMBOL)
    snapshot = repo.snapshots[0]
    book.apply_snapshot(
        bids=[(float(p), float(q)) for p, q in snapshot["bids"]],
        asks=[(float(p), float(q)) for p, q in snapshot["asks"]],
        last_update_id=snapshot["last_update_id"],
    )
    model._update_features(book, T0, DT_MS / 1000)
    last = dataset.samples[-1].ts
    for row in (row for row in repo.diffs if row["ts"] <= last):
        book.buffer_depth_update(
            {
                "first_update_id": row["u_from"],
                "final_update_id": row["u_to"],
                "bids": [(float(p), float(q)) for p, q in row["bids"]],
                "asks": [(float(p), float(q)) for p, q in row["asks"]],
            }
        )
        model._update_features(book, row["ts"], DT_MS / 1000)

    names = ("delta_ticks", "sigma")
    fitter = HazardFitter(rho_min=1e-6, rho_max=1e3)
    engine: list[list[float]] = []
    training: list[list[float]] = []
    for sample in (s for s in dataset.samples if s.ts == last):
        levels = book.bids if sample.side is OrderSide.BUY else book.asks
        best = max(levels) if sample.side is OrderSide.BUY else min(levels)
        sign = -1 if sample.side is OrderSide.BUY else 1
        price = round(best + sign * sample.delta_ticks * 0.01, 2)
        order = make_order("o", sample.side, 0.1, price)
        level, side_depth = sample.depth_level, sample.depth_side
        features = model._build_features(order, level, side_depth)
        engine.append(model._feature_vector(order, features, level, side_depth, names))
        training.append(fitter._feature_vector(sample, names))
    assert [row[0] for row in engine] == pytest.approx([row[0] for row in training], abs=1e-6)
    assert training[0][1] > 0
    assert [row[1] for row in engine] == pytest.approx([row[1] for row in training], rel=1e-3)
