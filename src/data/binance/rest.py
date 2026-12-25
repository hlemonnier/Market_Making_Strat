"""Thin async REST client for Binance."""

from __future__ import annotations

from typing import Any

import httpx

from core.config import Settings


class BinanceRestClient:
    """Download depth snapshots of one symbol."""

    def __init__(self, *, settings: Settings, symbol: str) -> None:
        self.settings = settings
        self.symbol = symbol
        rest_cfg = settings.venue_config.get("rest", {})
        base_url = rest_cfg.get(
            "base_url", settings.venue_config.get("api_base", "https://api.binance.com")
        )
        self._client = httpx.AsyncClient(base_url=base_url, timeout=15.0)

    async def get_depth_snapshot(self, *, limit: int = 5000) -> dict[str, Any]:
        params: dict[str, str | int] = {"symbol": self.symbol.upper(), "limit": limit}
        response = await self._client.get("/api/v3/depth", params=params)
        response.raise_for_status()
        return response.json()

    async def close(self) -> None:
        await self._client.aclose()


__all__ = ["BinanceRestClient"]
