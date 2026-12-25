"""Tests for exposure logger behaviour."""

from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import timedelta

import pytest

from core.types import OrderSide
from tests.offline_market import T0, MemoryRepository, make_order

ExposureLogger = importlib.import_module("strategy.as.exposures").ExposureLogger


@pytest.mark.asyncio
async def test_exposure_logger_records_window() -> None:
    repo = MemoryRepository()
    logger = ExposureLogger(repo=repo, symbol="BTCUSDC", tick_size=0.01)

    order = replace(make_order("ord-1", OrderSide.BUY, 0.01, 100.0), ts_created=T0)
    logger.start(order=order, mid=100.1)
    logger.record_fill(order_id="ord-1", quantity=0.003, ts=T0 + timedelta(seconds=2))
    await logger.stop(order_id="ord-1", ts_end=T0 + timedelta(seconds=5))

    assert len(repo.exposures) == 1
    row = repo.exposures[0]
    assert row["symbol"] == "BTCUSDC"
    assert row["side"] == OrderSide.BUY.name
    assert pytest.approx(row["time_exposed"], rel=1e-6) == 5.0
    assert row["fills_cnt"] == 1
    assert pytest.approx(row["fills_qty"], rel=1e-12) == 0.003
    assert pytest.approx(row["spread_avg"], rel=1e-12) == 0.2  # |100 - 100.1| * 2
