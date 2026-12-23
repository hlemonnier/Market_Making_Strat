"""Typed domain primitives shared across packages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Mapping, Optional


class EventType(str, Enum):
    TRADE = "trade"
    BOOK_TICKER = "book_ticker"
    DEPTH_SNAPSHOT = "depth_snapshot"
    DEPTH_UPDATE = "depth_update"


@dataclass(slots=True)
class MarketDataEvent:
    """Unified view of inbound market data."""

    type: EventType
    symbol: str
    venue: str
    ts_event: datetime
    ts_ingest: datetime
    payload: dict[str, object] = field(default_factory=dict)


# The market_data topic carries events, while md.* topics carry raw records.
MarketMessage = MarketDataEvent | Mapping[str, object]


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"
    POST_ONLY = "post_only"


class OrderStatus(str, Enum):
    NEW = "new"
    WORKING = "working"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(slots=True)
class Order:
    """Lifecycle state for a venue order."""

    order_id: str
    client_id: str
    symbol: str
    venue: str
    side: OrderSide
    type: OrderType
    price: float
    quantity: float
    ts_created: datetime
    status: OrderStatus = OrderStatus.NEW
    quantity_filled: float = 0.0
    # Time-in-force codes come from the venue policy enforced by OrderManager.
    tif: str = "DAY"
    stop_price: float | None = None
    # Configured by the venue. L2 also accepts last-trade stops.
    trigger_side: str | None = None
    ts_triggered: datetime | None = None
    ttl_ms: float | None = None
    run_id: str | None = None
    ts_ack: datetime | None = None
    ts_done: datetime | None = None

    @property
    def remaining(self) -> float:
        return max(self.quantity - self.quantity_filled, 0.0)

    @property
    def is_stop(self) -> bool:
        return self.stop_price is not None and self.ts_triggered is None

    # ``ts`` is the session time of the change. It defaults to the wall clock.
    def mark_working(self, ts: datetime | None = None) -> None:
        if self.status is OrderStatus.NEW:
            if self.ts_ack is None:
                self.ts_ack = ts or datetime.now(tz=timezone.utc)
            self.status = OrderStatus.WORKING

    def mark_triggered(self, ts: datetime) -> None:
        self.ts_triggered = ts
        self.status = OrderStatus.WORKING
        if self.ts_ack is None:
            self.ts_ack = ts

    def mark_filled(self, quantity: float, ts: datetime | None = None) -> None:
        self.quantity_filled += quantity
        if self.remaining <= 1e-12:
            self._finish(OrderStatus.FILLED, ts)
        else:
            self.status = OrderStatus.PARTIAL

    def mark_cancelled(self, ts: datetime | None = None) -> None:
        self._finish(OrderStatus.CANCELLED, ts)

    def mark_rejected(self, ts: datetime | None = None) -> None:
        self._finish(OrderStatus.REJECTED, ts)

    def _finish(self, status: OrderStatus, ts: datetime | None) -> None:
        self.status = status
        if self.ts_done is None:
            self.ts_done = ts or datetime.now(tz=timezone.utc)


@dataclass(slots=True)
class Fill:
    """Represents executed quantity against an order."""

    order_id: str
    symbol: str
    venue: str
    side: OrderSide
    price: float
    quantity: float
    fee: float
    liquidity: Literal["maker", "taker"]
    ts_event: datetime
    ts_ingest: datetime
    source: Optional[str] = None
    run_id: Optional[str] = None


@dataclass(slots=True)
class CancelRequest:
    """Request to cancel an existing order."""

    order_id: str
    reason: str | None = None
    ts: datetime | None = None


__all__ = [
    "EventType",
    "MarketDataEvent",
    "MarketMessage",
    "OrderSide",
    "OrderType",
    "OrderStatus",
    "Order",
    "Fill",
    "CancelRequest",
]
