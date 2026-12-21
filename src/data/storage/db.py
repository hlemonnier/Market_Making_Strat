"""Database engine helpers."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.ext.asyncio import create_async_engine as _create_async_engine

from core.config import ensure_async_driver


def create_async_engine(dsn: str, *, echo: bool = False) -> AsyncEngine:
    """Create an async SQLAlchemy engine with sensible defaults."""

    return _create_async_engine(
        ensure_async_driver(dsn),
        pool_pre_ping=True,
        future=True,
        echo=echo,
    )


__all__ = ["create_async_engine"]
