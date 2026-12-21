"""Pydantic models translating Binance payloads into domain types."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Dict

from pydantic import BaseModel, Field

from core.types import EventType, MarketDataEvent


def _to_datetime(ms: int | float) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


class TradePayload(BaseModel):
    event_type: str = Field(alias="e")
    event_time: int = Field(alias="E")
    symbol: str = Field(alias="s")
    trade_id: int = Field(alias="t")
    price: float = Field(alias="p")
    quantity: float = Field(alias="q")
    buyer_order_id: int = Field(alias="b")
    seller_order_id: int = Field(alias="a")
    trade_time: int = Field(alias="T")
    is_market_maker: bool = Field(alias="m")

    def to_event(self, venue: str) -> MarketDataEvent:
        payload = self.model_dump(mode="python")
        payload["liquidity"] = "maker" if self.is_market_maker else "taker"
        return MarketDataEvent(
            type=EventType.TRADE,
            symbol=self.symbol,
            venue=venue,
            ts_event=_to_datetime(self.trade_time),
            ts_ingest=_to_datetime(self.event_time),
            payload=payload,
        )


class AggTradePayload(BaseModel):
    event_type: str = Field(alias="e")
    event_time: int = Field(alias="E")
    symbol: str = Field(alias="s")
    agg_id: int = Field(alias="a")
    price: float = Field(alias="p")
    quantity: float = Field(alias="q")
    first_trade_id: int = Field(alias="f")
    last_trade_id: int = Field(alias="l")
    trade_time: int = Field(alias="T")
    is_market_maker: bool = Field(alias="m")

    def to_event(self, venue: str) -> MarketDataEvent:
        payload = self.model_dump(mode="python")
        payload["liquidity"] = "maker" if self.is_market_maker else "taker"
        return MarketDataEvent(
            type=EventType.TRADE,
            symbol=self.symbol,
            venue=venue,
            ts_event=_to_datetime(self.trade_time),
            ts_ingest=_to_datetime(self.event_time),
            payload=payload,
        )


class BookTickerPayload(BaseModel):
    event_type: str | None = Field(default=None, alias="e")
    event_time: int | None = Field(default=None, alias="E")
    transaction_time: int | None = Field(default=None, alias="T")
    symbol: str = Field(alias="s")
    update_id: int = Field(alias="u")
    bid_price: float = Field(alias="b")
    bid_qty: float = Field(alias="B")
    ask_price: float = Field(alias="a")
    ask_qty: float = Field(alias="A")

    def to_event(self, venue: str) -> MarketDataEvent:
        payload = self.model_dump(mode="python")
        event_ts: int | datetime | None = self.transaction_time or self.event_time
        if event_ts is None:
            event_ts = datetime.now(timezone.utc)
        ingest_ts = self.event_time or self.transaction_time or event_ts
        return MarketDataEvent(
            type=EventType.BOOK_TICKER,
            symbol=self.symbol,
            venue=venue,
            ts_event=_to_datetime(event_ts) if isinstance(event_ts, (int, float)) else event_ts,
            ts_ingest=_to_datetime(ingest_ts) if isinstance(ingest_ts, (int, float)) else ingest_ts,
            payload=payload,
        )


class DepthUpdatePayload(BaseModel):
    event_type: str = Field(alias="e")
    event_time: int = Field(alias="E")
    symbol: str = Field(alias="s")
    first_update_id: int = Field(alias="U")
    final_update_id: int = Field(alias="u")
    previous_final_update_id: int | None = Field(default=None, alias="pu")
    bids: list[list[str]] = Field(alias="b")
    asks: list[list[str]] = Field(alias="a")

    def to_event(self, venue: str) -> MarketDataEvent:
        payload: dict[str, object] = {
            "first_update_id": self.first_update_id,
            "final_update_id": self.final_update_id,
            "previous_final_update_id": self.previous_final_update_id,
            "bids": [[float(price), float(qty)] for price, qty in self.bids],
            "asks": [[float(price), float(qty)] for price, qty in self.asks],
        }
        return MarketDataEvent(
            type=EventType.DEPTH_UPDATE,
            symbol=self.symbol,
            venue=venue,
            ts_event=_to_datetime(self.event_time),
            ts_ingest=_to_datetime(self.event_time),
            payload=payload,
        )


_Payload = TradePayload | AggTradePayload | BookTickerPayload | DepthUpdatePayload

_PAYLOAD_FACTORIES: Dict[str, Callable[[dict[str, Any]], _Payload]] = {
    "trade": TradePayload.model_validate,
    "aggTrade": AggTradePayload.model_validate,
    "bookTicker": BookTickerPayload.model_validate,
    "depthUpdate": DepthUpdatePayload.model_validate,
}


def to_market_data(payload: dict[str, Any], venue: str) -> MarketDataEvent | None:
    """Convert a raw websocket payload into a `MarketDataEvent`."""

    event_type = payload.get("e")

    # bookTicker multiplex payloads omit the "e" field; detect via required keys.
    if event_type is None and {"b", "B", "a", "A", "s", "u"}.issubset(payload.keys()):
        event_type = "bookTicker"

    if event_type not in _PAYLOAD_FACTORIES:
        return None
    model = _PAYLOAD_FACTORIES[event_type](payload)
    return model.to_event(venue)


__all__ = [
    "TradePayload",
    "AggTradePayload",
    "BookTickerPayload",
    "DepthUpdatePayload",
    "to_market_data",
]
