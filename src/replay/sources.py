"""Sources used by the replayer."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from core.config import Settings
from core.types import MarketDataEvent


class ReplaySource(ABC):
    """Abstract async iterator over market data events."""

    def __init__(self, *, settings: Settings, symbol: str):
        self.settings = settings
        self.symbol = symbol

    @abstractmethod
    async def stream(self) -> AsyncIterator[MarketDataEvent]:  # pragma: no cover - interface
        ...


class EmptySource(ReplaySource):
    async def stream(self) -> AsyncIterator[MarketDataEvent]:
        if False:
            yield  # pragma: no cover - generator trick
        return


def build_source(kind: str, settings: Settings, symbol: str) -> ReplaySource:
    """Factory returning a concrete replay source."""

    if kind == "none":
        return EmptySource(settings=settings, symbol=symbol)
    raise NotImplementedError(f"Source '{kind}' not implemented yet")


__all__ = ["ReplaySource", "build_source"]
