"""Databases for tests that execute SQL.

``MM_TEST_DATABASE_URL`` names a Postgres server, not a database to use. Every test gets
a new database and drops it afterwards, so existing databases are never touched.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import asyncpg  # type: ignore[import-untyped]
import pytest
import pytest_asyncio

from core.config import PROJECT_ROOT, Settings, get_app_config
from data.storage.repo import MarketDataRepository
from tests.offline_market import SYMBOL, VENUE

SERVER_VARIABLE = "MM_TEST_DATABASE_URL"
MIGRATIONS = sorted((PROJECT_ROOT / "src/data/storage/migrations").glob("*.sql"))


@dataclass(frozen=True)
class Database:
    url: str

    def query(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        async def run() -> list[dict[str, Any]]:
            connection = await asyncpg.connect(self.url)
            try:
                return [dict(row) for row in await connection.fetch(sql, *args)]
            finally:
                await connection.close()

        return asyncio.run(run())

    def execute(self, script: str) -> None:
        async def run() -> None:
            connection = await asyncpg.connect(self.url)
            try:
                await connection.execute(script)
            finally:
                await connection.close()

        asyncio.run(run())

    def migrate(self, files: list[Path]) -> None:
        for path in files:
            self.execute(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def server() -> Database:
    url = os.environ.get(SERVER_VARIABLE)
    if not url:
        pytest.skip(f"{SERVER_VARIABLE} is not set")
    return Database(url)


def _create(server: Database, template: str = "template1") -> tuple[str, Database]:
    name = f"mm_sim_test_{uuid.uuid4().hex}"
    server.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
    return name, Database(urlsplit(server.url)._replace(path=f"/{name}").geturl())


def _drop(server: Database, name: str) -> None:
    server.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
def empty_database(server: Database) -> Iterator[Database]:
    name, database = _create(server)
    yield database
    _drop(server, name)


@pytest.fixture(scope="session")
def _migrated_template(server: Database) -> Iterator[str]:
    name, database = _create(server)
    try:
        database.migrate(MIGRATIONS)
        yield name
    finally:
        _drop(server, name)


@pytest.fixture
def database(
    server: Database, _migrated_template: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Database]:
    """A migrated database that the application is configured to use."""

    name, database = _create(server, _migrated_template)
    # The same form as DATABASE_URL in .env.example.
    monkeypatch.setenv("DATABASE_URL", f"{database.url}?sslmode=disable")
    get_app_config.cache_clear()
    yield database
    _drop(server, name)


@pytest_asyncio.fixture
async def repo(database: Database) -> AsyncIterator[MarketDataRepository]:
    repository = MarketDataRepository(settings=Settings.load(VENUE, symbol=SYMBOL))
    yield repository
    await repository.close()
