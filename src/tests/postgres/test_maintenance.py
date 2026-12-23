"""The maintenance commands must work on the migrated schema.

Failure modes covered:
- daily partitions cannot be created, or only before the first row of that day
- retention deletes nothing, or deletes recent rows
- vacuum stops on the first table that needs it
"""

from __future__ import annotations

import importlib
import time
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from tests.postgres.conftest import Database

maintenance = importlib.import_module("scripts.run_data_maintenance")
pytestmark = pytest.mark.postgres


def _run(*args: str) -> str:
    result = CliRunner().invoke(maintenance.app, list(args))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def _insert_quote(database: Database, ts: datetime) -> None:
    database.query(
        "INSERT INTO mm.md_bbo (ts, symbol, bid, bid_sz, ask, ask_sz) "
        "VALUES ($1, 'BTCUSDC', 100, 1, 101, 1)",
        ts,
    )


def _partitions(database: Database) -> list[str]:
    rows = database.query("SELECT tableoid::regclass::text AS name FROM mm.md_bbo ORDER BY ts")
    return [row["name"] for row in rows]


def test_daily_partitions_take_over_rows_already_stored(database: Database) -> None:
    now = datetime.now(timezone.utc)
    _insert_quote(database, now)
    assert _partitions(database) == ["mm.md_bbo_default"]

    _run("ensure-partitions", "--days-back", "1", "--days-forward", "2")
    today = f"mm.md_bbo_p{now:%Y%m%d}"
    assert _partitions(database) == [today]

    tomorrow = now + timedelta(days=1)
    _insert_quote(database, tomorrow)
    _insert_quote(database, now + timedelta(days=30))
    assert _partitions(database) == [today, f"mm.md_bbo_p{tomorrow:%Y%m%d}", "mm.md_bbo_default"]
    _run("ensure-partitions", "--days-back", "1", "--days-forward", "2")
    assert len(_partitions(database)) == 3


def test_retention_only_removes_old_rows(database: Database) -> None:
    now = datetime.now(timezone.utc)
    for age in (20, 13, 0):
        _insert_quote(database, now - timedelta(days=age))
    output = _run("retention", "--md-bbo-days", "14")
    assert "mm.md_bbo: removed 1 rows" in output
    assert len(_partitions(database)) == 2


def test_vacuum_cleans_bloated_tables(database: Database) -> None:
    database.execute("""
        INSERT INTO mm.symbols (symbol, tick_size, lot_size, min_notional)
        SELECT 'S' || i, 1, 1, 1 FROM generate_series(1, 200) AS i;
        DELETE FROM mm.symbols;
        """)
    dead = "SELECT n_dead_tup FROM pg_stat_user_tables WHERE relname = 'symbols'"
    deadline = time.monotonic() + 10
    while database.query(dead)[0]["n_dead_tup"] == 0:
        assert time.monotonic() < deadline, "Postgres did not report the deleted rows"
        time.sleep(0.1)
    assert 'mm."symbols"' in _run("vacuum")
    deadline = time.monotonic() + 10
    while database.query(dead)[0]["n_dead_tup"] > 0:
        assert time.monotonic() < deadline, "the table was not vacuumed"
        time.sleep(0.1)
