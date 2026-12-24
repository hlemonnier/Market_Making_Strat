"""Level-1 paper matching engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Mapping

from core.types import EventType, MarketDataEvent, Order, OrderSide
from simulator.paper_engine import PaperEngine

_EPS = 1e-12


@dataclass
class L1Engine(PaperEngine):
    """Match against the best bid and ask only, up to their displayed quantity."""

    # The configuration may still request L2. Scripts and tests override it.
    source: ClassVar[str] = "paper_l1"

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.symbol:
            return
        self._record_event(event)
        if event.type is EventType.BOOK_TICKER:
            payload: Mapping[str, Any] = event.payload
            bid_price = float(payload.get("bid_price", 0.0))
            ask_price = float(payload.get("ask_price", 0.0))
            # Each quote replaces the previous one. Older levels are no longer visible.
            if bid_price > 0:
                self.book.bids.clear()
                self.book.update_bid(bid_price, float(payload.get("bid_qty", 0.0)))
            if ask_price > 0:
                self.book.asks.clear()
                self.book.update_ask(ask_price, float(payload.get("ask_qty", 0.0)))
            await self._match_crossed_orders()
            self._observe_queues()
        elif event.type is EventType.TRADE:
            await self._match_trade(event)
        await self._expire_orders(event.ts_event)
        if event.type in {EventType.BOOK_TICKER, EventType.TRADE}:
            await self._evaluate_stop_orders(event.ts_event)

    def _displayed_at(self, order: Order) -> float | None:
        best = self.book.best_bid() if order.side is OrderSide.BUY else self.book.best_ask()
        if best is None:
            return None
        behind = best[0] - order.price if order.side is OrderSide.BUY else order.price - best[0]
        if behind > _EPS:
            return None
        return best[1] if behind >= -_EPS else 0.0

    def _resting_liquidity(self) -> Literal["maker", "taker"]:
        return "maker" if self._rng.random() < self.rules.maker_fill_ratio else "taker"

    def metrics_snapshot(self) -> dict[str, float | int | dict[str, object] | None]:
        return {
            "events_processed": self._events_processed,
            "resync_count": 0,
            "engine_dt_ms_mean": None,
            "hazard": {},
        }


__all__ = ["L1Engine"]
