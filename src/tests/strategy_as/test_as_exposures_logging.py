"""Tests for exposure logger behaviour."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.types import Order, OrderSide, OrderStatus, OrderType
import importlib

ExposureLogger = importlib.import_module("strategy.as.exposures").ExposureLogger


class DummyRepo:
    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    async def insert_exposure_batch(self, rows):
        self.rows.extend(rows)
        return len(rows)


@pytest.mark.asyncio
async def test_exposure_logger_records_window() -> None:
    repo = DummyRepo()
    logger = ExposureLogger(repo=repo, symbol="BTCUSDC", tick_size=0.01)

    ts_created = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    order = Order(
        order_id="ord-1",
        client_id="ord-1",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=100.0,
        quantity=0.01,
        ts_created=ts_created,
    )
    logger.start(order=order, delta_ticks=2, mid=100.1)
    logger.record_fill(order_id="ord-1", quantity=0.003)
    ts_end = ts_created + timedelta(seconds=5)
    await logger.stop(order_id="ord-1", ts_end=ts_end)

    assert len(repo.rows) == 1
    row = repo.rows[0]
    assert row["symbol"] == "BTCUSDC"
    assert row["side"] == OrderSide.BUY.name
    assert pytest.approx(row["time_exposed"], rel=1e-6) == 5.0
    assert row["fills_cnt"] == 1
    assert pytest.approx(row["fills_qty"], rel=1e-12) == 0.003
    assert pytest.approx(row["spread_avg"], rel=1e-12) == 0.2  # |100 - 100.1| * 2
