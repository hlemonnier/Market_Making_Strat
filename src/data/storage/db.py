"""Database engine helpers."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.ext.asyncio import create_async_engine as _create_async_engine


def create_async_engine(dsn: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine with sensible defaults."""

    return _create_async_engine(dsn, pool_pre_ping=True)


__all__ = ["create_async_engine"]
