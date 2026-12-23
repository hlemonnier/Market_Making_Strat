"""Local order book utilities for the paper simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

from core.types import OrderSide


class OrderBookOutOfSync(Exception):
    """Raised when the local book loses sync with the upstream feed."""


@dataclass
class OrderBook:
    symbol: str
    bids: Dict[float, float] = field(default_factory=dict)
    asks: Dict[float, float] = field(default_factory=dict)
    last_update_id: int | None = None
    _buffer: list[dict[str, Any]] = field(default_factory=list)

    # --- L1 helpers (legacy) -------------------------------------------------
    def update_bid(self, price: float, quantity: float) -> None:
        if quantity <= 0:
            self.bids.pop(price, None)
        else:
            self.bids[price] = quantity

    def update_ask(self, price: float, quantity: float) -> None:
        if quantity <= 0:
            self.asks.pop(price, None)
        else:
            self.asks[price] = quantity

    def best_bid(self) -> Tuple[float, float] | None:
        if not self.bids:
            return None
        price = max(self.bids)
        return price, self.bids[price]

    def best_ask(self) -> Tuple[float, float] | None:
        if not self.asks:
            return None
        price = min(self.asks)
        return price, self.asks[price]

    def ladder(self, depth: int = 5) -> dict[str, List[Tuple[float, float]]]:
        bids = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[:depth]
        asks = sorted(self.asks.items(), key=lambda x: x[0])[:depth]
        return {"bids": bids, "asks": asks}

    # --- L2 helpers ----------------------------------------------------------
    def apply_snapshot(
        self,
        *,
        bids: Iterable[Tuple[float, float]],
        asks: Iterable[Tuple[float, float]],
        last_update_id: int,
    ) -> None:
        self.bids = {price: qty for price, qty in bids if qty > 0}
        self.asks = {price: qty for price, qty in asks if qty > 0}
        self.last_update_id = last_update_id
        self._replay_buffered_updates()

    def mark_out_of_sync(self, update: dict[str, Any]) -> None:
        """Drop the sequence after a gap and buffer ``update`` for the next snapshot."""

        self.last_update_id = None
        self._buffer = [update]

    def buffer_depth_update(self, update: dict[str, Any]) -> None:
        """Buffer an update until the snapshot is ready."""

        if self.last_update_id is None:
            self._buffer.append(update)
        else:
            self._apply_depth_update(update)

    def _replay_buffered_updates(self) -> None:
        if self.last_update_id is None or not self._buffer:
            return
        self._buffer.sort(key=lambda item: item["final_update_id"])
        try:
            for update in self._buffer:
                self._apply_depth_update(update)
        except OrderBookOutOfSync:
            # The snapshot is too old. Keep the updates for a newer one.
            self.last_update_id = None
            raise
        self._buffer = []

    def _apply_depth_update(self, update: dict[str, Any]) -> None:
        if self.last_update_id is None:
            self._buffer.append(update)
            return

        first_uid = update["first_update_id"]
        final_uid = update["final_update_id"]

        if final_uid <= self.last_update_id:
            return  # stale event
        if first_uid > self.last_update_id + 1:
            raise OrderBookOutOfSync(
                f"Gap detected: have {self.last_update_id}, received {first_uid}-{final_uid}"
            )
        if first_uid <= self.last_update_id + 1 <= final_uid:
            self._apply_depth_levels(update["bids"], side=OrderSide.BUY)
            self._apply_depth_levels(update["asks"], side=OrderSide.SELL)
            self.last_update_id = final_uid
        else:
            # Overlaps entirely but does not advance sequence – drop silently.
            return

    def _apply_depth_levels(
        self, levels: Iterable[Tuple[float, float]], *, side: OrderSide
    ) -> None:
        book = self.bids if side is OrderSide.BUY else self.asks
        for price, qty in levels:
            if qty <= 0:
                book.pop(price, None)
            else:
                book[price] = qty

    def consume(
        self, side: OrderSide, quantity: float, *, limit_price: float | None = None
    ) -> list[Tuple[float, float]]:
        """Consume volume from the opposite side of the book."""

        fills: list[Tuple[float, float]] = []
        remaining = quantity
        book = self.asks if side is OrderSide.BUY else self.bids
        prices = sorted(book.keys()) if side is OrderSide.BUY else sorted(book.keys(), reverse=True)

        for price in prices:
            if remaining <= 0:
                break
            if limit_price is not None:
                if side is OrderSide.BUY and price > limit_price:
                    break
                if side is OrderSide.SELL and price < limit_price:
                    break
            available = book.get(price, 0.0)
            if available <= 0:
                continue
            traded = min(available, remaining)
            if traded > 0:
                book[price] = max(available - traded, 0.0)
                if book[price] <= 0:
                    book.pop(price, None)
                fills.append((price, traded))
                remaining -= traded
        return fills

    def total_available(self, side: OrderSide, limit_price: float | None = None) -> float:
        book = self.asks if side is OrderSide.BUY else self.bids
        total = 0.0
        for price, qty in book.items():
            if limit_price is not None:
                if side is OrderSide.BUY and price > limit_price:
                    continue
                if side is OrderSide.SELL and price < limit_price:
                    continue
            total += qty
        return total


__all__ = ["OrderBook", "OrderBookOutOfSync"]
