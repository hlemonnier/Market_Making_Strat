"""The calibration dataset must be exact, small in memory and robust to gaps.

Failure modes covered:
- the whole book is copied at every step, so ten minutes of data need gigabytes
- fills and queue times differ from what the recorded levels did
- a reconnection inside the window stops the calibration
- a sample reads its future across a gap in the recording
"""

from __future__ import annotations

import asyncio
import math
import tracemalloc
from datetime import timedelta

import pytest

from core.types import OrderSide
from tests.offline_market import (
    T0,
    MemoryRepository,
    build_dataset,
    record_market,
    record_queue_market,
)

ACTIVITY = (0.3, 0.15, 0.08, 0.04)
SIZES = (0.2, 0.5)


def test_samples_match_the_recorded_levels() -> None:
    repo = MemoryRepository()
    record_queue_market(repo, activity=ACTIVITY, seconds=40)
    dataset = asyncio.run(build_dataset(repo, T0, 30, dt_ms=200, sizes=SIZES))

    # Rebuild each level from the raw rows, without the code under test.
    times = [T0 + timedelta(milliseconds=200 * i) for i in range(152)]
    history: dict[tuple[OrderSide, int], list[float]] = {}
    for side, key in ((OrderSide.BUY, "bids"), (OrderSide.SELL, "asks")):
        for i, (price, quantity) in enumerate(repo.snapshots[0][key]):
            changes = [
                (row["ts"], float(q))
                for row in repo.diffs
                for p, q in row[key]
                if p == price and row["ts"] <= T0 + timedelta(seconds=30)
            ]
            history[side, i] = [
                next((q for ts, q in reversed(changes) if ts <= t), float(quantity)) for t in times
            ]

    assert len(dataset) == 151 * 2 * 4 * 2
    assert {sample.side for sample in dataset.samples} == {OrderSide.BUY, OrderSide.SELL}
    noon = dataset.samples[0]
    assert (noon.tod_sin, noon.tod_cos) == pytest.approx((0.0, -1.0))
    for sample in dataset.samples[::7]:
        step = times.index(sample.ts)
        path = history[sample.side, sample.delta_ticks][step:]
        assert sample.queue_ahead == path[0]
        assert sample.delta_qty_total == pytest.approx(max(path[0] - path[1], 0.0))
        queue, order, ttf = path[0], sample.order_size, math.inf
        filled = dict.fromkeys(dataset.horizons, 0.0)
        for i in range(1, len(path)):
            lost = max(path[i - 1] - path[i], 0.0)
            ahead = min(lost, queue)
            fill = min(lost - ahead, order)
            queue, order = queue - ahead, order - fill
            for horizon in filled:
                filled[horizon] += fill if 0.2 * i <= horizon + 1e-9 else 0.0
            if queue <= 1e-9 and ttf == math.inf:
                ttf = 0.2 * i
            if order <= 1e-9:
                break
        assert sample.ttf == pytest.approx(ttf)
        for horizon, quantity in filled.items():
            assert sample.fill_ratios[horizon] == pytest.approx(quantity / sample.order_size)


def test_memory_does_not_grow_with_the_depth_of_the_book() -> None:
    repo = MemoryRepository()
    record_queue_market(repo, activity=ACTIVITY, seconds=60, levels=5_000)
    tracemalloc.start()
    try:
        dataset = asyncio.run(build_dataset(repo, T0, 60, dt_ms=100, sizes=SIZES))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(dataset) == 600 * 2 * 4 * 2 + 2 * 4 * 2
    # Copying 10,000 levels at each of the 600 steps takes more than 500 MB.
    assert peak < 60e6


def test_a_reconnection_splits_the_window() -> None:
    repo = MemoryRepository()
    last_id = record_queue_market(repo, activity=ACTIVITY, seconds=10)
    resumed = T0 + timedelta(seconds=20)
    record_queue_market(
        repo, activity=ACTIVITY, start=resumed, seconds=20, first_update_id=last_id + 900, seed=2
    )
    # As recorded live: the new snapshot is stored after the first diffs that follow it.
    repo.snapshots[1]["ts_snapshot"] = resumed + timedelta(milliseconds=350)
    dataset = asyncio.run(build_dataset(repo, T0, 38, dt_ms=100, sizes=SIZES))
    covered = {sample.ts for sample in dataset.samples}
    assert min(covered) == T0
    assert max(covered) > resumed + timedelta(seconds=15)
    # Nothing is known between the last diff before the gap and the new snapshot.
    assert not any(
        T0 + timedelta(seconds=20) <= ts < resumed + timedelta(milliseconds=350) for ts in covered
    )
    before = [s for s in dataset.samples if s.ts < resumed]
    assert all(s.ttf == math.inf or s.ts + timedelta(seconds=s.ttf) < resumed for s in before)


def test_a_moving_market_keeps_its_levels() -> None:
    repo = MemoryRepository()
    record_market(repo, seconds=20)
    dataset = asyncio.run(build_dataset(repo, T0, 15, dt_ms=500, sizes=SIZES))
    assert len(dataset) == 31 * 2 * 4 * 2
    assert {sample.delta_ticks for sample in dataset.samples} == {0, 1, 2, 3}
    assert all(sample.queue_ahead > 0 for sample in dataset.samples)
