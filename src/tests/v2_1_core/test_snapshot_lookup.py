"""A replay without a start time must begin at the first recorded snapshot.

Failure modes covered:
- without a bound the query returns the newest snapshot, so every earlier diff is skipped
- with a bound the query stops returning the closest earlier snapshot
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from core.config import Settings
from data.storage.repo import MarketDataRepository
from tests.offline_market import SYMBOL, T0, VENUE


class RecordingEngine:
    def __init__(self) -> None:
        self.sql = ""

    @asynccontextmanager
    async def connect(self):
        yield self

    async def execute(self, statement: Any) -> "RecordingEngine":
        self.sql = str(statement.compile(dialect=postgresql.dialect()))
        return self

    def first(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(("ts", "newest_first"), [(None, False), (T0, True)])
async def test_snapshot_query_direction(ts: datetime | None, newest_first: bool) -> None:
    engine = RecordingEngine()
    settings = Settings.load(VENUE, symbol=SYMBOL)
    repo = MarketDataRepository(settings=settings, engine=engine)  # type: ignore[arg-type]
    await repo.get_last_snapshot_before(SYMBOL, ts)
    assert "ORDER BY mm.md_l2_snapshot.ts_snapshot" in engine.sql
    assert ("ts_snapshot DESC" in engine.sql) is newest_first
    assert ("ts_snapshot <=" in engine.sql) is newest_first
