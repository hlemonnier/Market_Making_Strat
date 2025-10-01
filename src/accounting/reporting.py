"""Reporting utilities."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from core.types import EventType, Fill, MarketDataEvent

from accounting.ledger import Ledger
from accounting.pnl import conservative_mark, mid_mark


@dataclass
class SessionReport:
    cash: float
    position: float
    fees_paid: float
    unrealised_pnl: float
    total_pnl: float


@dataclass
class SessionAccounting:
    """Track fills and produce conservative PnL snapshots."""

    mark_mode: str = "bid_ask"
    ledger: Ledger = field(default_factory=Ledger)
    last_bid: Optional[float] = None
    last_ask: Optional[float] = None
    last_mid: Optional[float] = None
    fills: int = 0

    async def on_fill(self, fill: Fill) -> None:
        self.ledger.apply_fill(side=fill.side, price=fill.price, quantity=fill.quantity, fee=fill.fee)
        self.fills += 1

    async def on_market_data(self, event: MarketDataEvent) -> None:
        if event.type is not EventType.BOOK_TICKER:
            return
        payload = event.payload
        bid = float(payload.get("bid_price", 0.0)) or None
        ask = float(payload.get("ask_price", 0.0)) or None
        if bid is not None:
            self.last_bid = bid
        if ask is not None:
            self.last_ask = ask
        if bid is not None and ask is not None:
            self.last_mid = (bid + ask) / 2

    def snapshot(self) -> SessionReport:
        if self.mark_mode.lower() == "mid":
            unrealised = mid_mark(self.ledger.position, self.last_mid)
        else:
            unrealised = conservative_mark(self.ledger.position, self.last_bid, self.last_ask)
        total = self.ledger.cash + unrealised
        return SessionReport(
            cash=self.ledger.cash,
            position=self.ledger.position,
            fees_paid=self.ledger.fees_paid,
            unrealised_pnl=unrealised,
            total_pnl=total,
        )


__all__ = ["SessionReport", "SessionAccounting"]
