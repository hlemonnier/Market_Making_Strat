"""Convenience listeners that persist bus events into storage."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.eventbus import EventBus
from core.types import Fill, Order
from data.storage.repo import MarketDataRepository

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TradingSink:
    """Subscribe to order and fill events and persist them via a repository."""

    repo: MarketDataRepository | None
    bus: EventBus
    run_id: str | None = None

    def __post_init__(self) -> None:
        if self.repo is None:
            return
        self.bus.subscribe("orders_in", self._on_order_event)
        self.bus.subscribe("order_updates", self._on_order_event)
        self.bus.subscribe("fills", self._on_fill)

    async def _on_order_event(self, order: Order) -> None:
        if self.repo is None:
            return
        try:
            await self.repo.upsert_order(order, run_id=self.run_id)
        except Exception:  # pragma: no cover - defensive logging
            LOGGER.exception("Failed to persist order %s", order.order_id)

    async def _on_fill(self, fill: Fill) -> None:
        if self.repo is None:
            return
        try:
            await self.repo.insert_fill(fill, run_id=self.run_id)
        except Exception:  # pragma: no cover - defensive logging
            LOGGER.exception("Failed to persist fill for order %s", fill.order_id)


__all__ = ["TradingSink"]
