"""The SQL migrations must produce the schema that the code uses.

Failure modes covered:
- a migration fails on an empty database
- a table or column used by the code is missing, or has another type or key
- upgrading a database that already holds data loses rows or reuses their IDs
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import Connection, UniqueConstraint, inspect
from sqlalchemy.dialects import postgresql

from data.storage import models as m
from data.storage.repo import MarketDataRepository
from tests.postgres.conftest import MIGRATIONS, Database

pytestmark = pytest.mark.postgres


def _describe(connection: Connection, table: str) -> dict[str, Any]:
    inspector = inspect(connection)
    dialect = postgresql.dialect()
    return {
        "columns": {
            column["name"]: (column["type"].compile(dialect=dialect), column["nullable"])
            for column in inspector.get_columns(table, schema=m.SCHEMA)
        },
        "primary_key": set(
            inspector.get_pk_constraint(table, schema=m.SCHEMA)["constrained_columns"]
        ),
        "unique": {
            frozenset(constraint["column_names"])
            for constraint in inspector.get_unique_constraints(table, schema=m.SCHEMA)
        },
    }


@pytest.mark.asyncio
async def test_migrated_tables_match_the_models(repo: MarketDataRepository) -> None:
    dialect = postgresql.dialect()
    for table in m.metadata.sorted_tables:
        expected = {
            "columns": {
                column.name: (column.type.compile(dialect=dialect), bool(column.nullable))
                for column in table.columns
            },
            "primary_key": {column.name for column in table.primary_key},
            "unique": {
                frozenset(column.name for column in constraint.columns)
                for constraint in table.constraints
                if isinstance(constraint, UniqueConstraint)
            },
        }
        async with repo.engine.connect() as connection:
            actual = await connection.run_sync(_describe, table.name)
        assert actual == expected, table.name


def test_upgrade_keeps_recorded_market_data(empty_database: Database) -> None:
    before = [path for path in MIGRATIONS if path.name < "0006"]
    empty_database.migrate(before)
    empty_database.execute("""
        INSERT INTO mm.md_bbo (id, ts, symbol, bid, bid_sz, ask, ask_sz)
        VALUES (41, '2025-01-01T12:00Z', 'BTCUSDC', 100, 1, 101, 1);
        INSERT INTO mm.md_l2_diff (id, ts, symbol, u_from, u_to, bids, asks)
        VALUES (57, '2025-01-01T12:00Z', 'BTCUSDC', 1, 2, '[["100", "1"]]', '[]');
        """)
    empty_database.migrate([path for path in MIGRATIONS if path not in before])

    empty_database.execute("""
        INSERT INTO mm.md_bbo (ts, symbol, bid, bid_sz, ask, ask_sz)
        VALUES ('2025-01-02T12:00Z', 'BTCUSDC', 100, 1, 101, 1);
        INSERT INTO mm.md_l2_diff (ts, symbol, u_from, u_to, bids, asks)
        VALUES ('2025-01-02T12:00Z', 'BTCUSDC', 3, 4, '[]', '[]');
        """)
    ids = {
        table: [row["id"] for row in empty_database.query(f"SELECT id FROM mm.{table} ORDER BY id")]
        for table in ("md_bbo", "md_l2_diff")
    }
    assert ids == {"md_bbo": [41, 42], "md_l2_diff": [57, 58]}
