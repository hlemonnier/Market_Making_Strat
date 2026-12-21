"""Thin async REST client for Binance historical data."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from core.config import Settings
from data.storage.repo import MarketDataRepository


class BinanceRestClient:
    """Wrap Binance REST endpoints required for backfills."""

    def __init__(self, *, settings: Settings, symbol: str) -> None:
        self.settings = settings
        self.symbol = symbol
        rest_cfg = settings.venue_config.get("rest", {})
        base_url = rest_cfg.get(
            "base_url", settings.venue_config.get("api_base", "https://api.binance.com")
        )
        self._client = httpx.AsyncClient(base_url=base_url, timeout=15.0)

    async def backfill(
        self,
        *,
        repo: MarketDataRepository,
        symbol: str,
        start: datetime | None,
        end: datetime | None,
    ) -> None:
        """Placeholder coroutine for future backfill routines."""
        return None

    async def fetch_depth_snapshot(self, *, limit: int = 5000) -> dict[str, Any]:
        params = {"symbol": self.symbol.upper(), "limit": limit}
        return await self._request("/api/v3/depth", params=params)

    async def get_depth_snapshot(self, *, limit: int = 5000) -> dict[str, Any]:
        """Compatibility alias for existing call sites expecting `get_depth_snapshot`."""

        return await self.fetch_depth_snapshot(limit=limit)

    async def fetch_and_store_depth_snapshot(
        self,
        repo: MarketDataRepository,
        *,
        limit: int = 5000,
    ) -> dict[str, Any]:
        snapshot = await self.fetch_depth_snapshot(limit=limit)
        payload = {
            "ts": datetime.now(timezone.utc),
            "symbol": self.symbol.upper(),
            "last_update_id": snapshot.get("lastUpdateId"),
            "bids": snapshot.get("bids", []),
            "asks": snapshot.get("asks", []),
            "source": "rest",
        }
        await repo.insert_snapshot(payload)
        return snapshot

    async def exchange_info(self) -> dict[str, Any]:
        params = {"symbol": self.symbol.upper()}
        return await self._request("/api/v3/exchangeInfo", params=params)

    async def _request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = await self._client.get(path, params=params or {})
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        await self._client.aclose()


__all__ = ["BinanceRestClient"]
