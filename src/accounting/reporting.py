"""Reporting utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Dict, Mapping, Optional, Tuple

from accounting.ledger import Ledger
from accounting.pnl import conservative_mark, mid_mark
from core.types import EventType, Fill, MarketDataEvent


def _compute_bps(
    total_pnl: float, fees_paid: float, notional_traded: float
) -> Tuple[Optional[float], Optional[float]]:
    if notional_traded <= 0.0:
        return None, None
    gross_pnl = total_pnl + fees_paid
    bps_gross = gross_pnl / notional_traded * 10_000
    bps_net = total_pnl / notional_traded * 10_000
    return bps_gross, bps_net


@dataclass
class SessionReport:
    cash: float
    position: float
    fees_paid: float
    unrealised_pnl: float
    total_pnl: float
    notional_traded: float

    @cached_property
    def _bps_pair(self) -> Tuple[Optional[float], Optional[float]]:
        return _compute_bps(self.total_pnl, self.fees_paid, self.notional_traded)

    @property
    def bps(self) -> Optional[float]:
        return self._bps_pair[0]

    @property
    def bps_net(self) -> Optional[float]:
        return self._bps_pair[1]


@dataclass
class SymbolSessionReport(SessionReport):
    symbol: str
    fills: int
    last_mid: Optional[float] = None


@dataclass
class MultiSessionReport:
    total: SessionReport
    per_symbol: list[SymbolSessionReport]
    fills_total: int


def _coerce_price(payload: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        raw = payload.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value == 0.0:
            continue
        return value
    return None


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
        self.ledger.apply_fill(
            side=fill.side, price=fill.price, quantity=fill.quantity, fee=fill.fee
        )
        self.fills += 1

    async def on_market_data(self, event: MarketDataEvent) -> None:
        if event.type is not EventType.BOOK_TICKER:
            return
        payload = event.payload
        bid = _coerce_price(payload, "bid_price", "bid", "b")
        ask = _coerce_price(payload, "ask_price", "ask", "a")
        if bid is not None:
            self.last_bid = bid
        if ask is not None:
            self.last_ask = ask
        if bid is not None and ask is not None and ask > bid:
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
            notional_traded=self.ledger.notional_traded,
        )


@dataclass
class _SymbolAccounting:
    ledger: Ledger = field(default_factory=Ledger)
    last_bid: Optional[float] = None
    last_ask: Optional[float] = None
    last_mid: Optional[float] = None
    fills: int = 0


@dataclass
class MultiSessionAccounting:
    """Aggregate SessionAccounting across multiple symbols."""

    mark_mode: str = "bid_ask"
    seed_symbols: tuple[str, ...] = ()
    _symbols: Dict[str, _SymbolAccounting] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for symbol in self.seed_symbols:
            key = symbol.upper()
            if key not in self._symbols:
                self._symbols[key] = _SymbolAccounting()

    def _ensure(self, symbol: str) -> _SymbolAccounting:
        key = symbol.upper()
        store = self._symbols.get(key)
        if store is None:
            store = _SymbolAccounting()
            self._symbols[key] = store
        return store

    async def on_fill(self, fill: Fill) -> None:
        symbol_store = self._ensure(fill.symbol)
        symbol_store.ledger.apply_fill(
            side=fill.side, price=fill.price, quantity=fill.quantity, fee=fill.fee
        )
        symbol_store.fills += 1

    async def on_market_data(self, event: MarketDataEvent) -> None:
        if event.type is not EventType.BOOK_TICKER:
            return
        store = self._ensure(event.symbol)
        payload = event.payload
        bid = _coerce_price(payload, "bid_price", "bid", "b")
        ask = _coerce_price(payload, "ask_price", "ask", "a")
        if bid is not None:
            store.last_bid = bid
        if ask is not None:
            store.last_ask = ask
        if bid is not None and ask is not None and ask > bid:
            store.last_mid = (bid + ask) / 2

    def _mark(self, store: _SymbolAccounting) -> tuple[float, float]:
        if self.mark_mode.lower() == "mid":
            unrealised = mid_mark(store.ledger.position, store.last_mid)
        else:
            unrealised = conservative_mark(store.ledger.position, store.last_bid, store.last_ask)
        total = store.ledger.cash + unrealised
        return unrealised, total

    def snapshot(self) -> MultiSessionReport:
        reports: list[SymbolSessionReport] = []
        agg_cash = 0.0
        agg_position = 0.0
        agg_fees = 0.0
        agg_unreal = 0.0
        agg_total = 0.0
        agg_fills = 0
        agg_notional = 0.0
        for symbol, store in sorted(self._symbols.items()):
            unrealised, total = self._mark(store)
            agg_cash += store.ledger.cash
            agg_position += store.ledger.position
            agg_fees += store.ledger.fees_paid
            agg_unreal += unrealised
            agg_total += total
            agg_fills += store.fills
            notional_traded = store.ledger.notional_traded
            agg_notional += notional_traded
            reports.append(
                SymbolSessionReport(
                    symbol=symbol,
                    cash=store.ledger.cash,
                    position=store.ledger.position,
                    fees_paid=store.ledger.fees_paid,
                    unrealised_pnl=unrealised,
                    total_pnl=total,
                    notional_traded=notional_traded,
                    fills=store.fills,
                    last_mid=store.last_mid,
                )
            )

        total_report = SessionReport(
            cash=agg_cash,
            position=agg_position,
            fees_paid=agg_fees,
            unrealised_pnl=agg_unreal,
            total_pnl=agg_total,
            notional_traded=agg_notional,
        )
        return MultiSessionReport(total=total_report, per_symbol=reports, fills_total=agg_fills)


__all__ = [
    "SessionReport",
    "SymbolSessionReport",
    "MultiSessionReport",
    "SessionAccounting",
    "MultiSessionAccounting",
]
