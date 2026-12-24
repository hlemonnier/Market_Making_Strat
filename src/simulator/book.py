"""Local order book utilities for the paper simulator."""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any, Dict, Iterable, Iterator, List, Tuple

from core.types import OrderSide

_price = itemgetter(0)
_rank = itemgetter(1)


class OrderBookOutOfSync(Exception):
    """Raised when the local book loses sync with the upstream feed."""


class PriceLevels(Dict[float, float]):
    """Quantities by price on one side of a book, with the prices also kept in order.

    Callers may read and change it like any dict. Every method that can add or remove a
    price updates the index, or drops it so that the next lookup builds a new one.
    """

    __slots__ = ("_index", "_next_rank")

    def __init__(self, levels: Any = ()) -> None:
        super().__init__(levels)
        # Prices in ascending order, each with its rank in the iteration order of the dict.
        self._index: List[Tuple[float, int]] | None = None
        self._next_rank = 0

    def __reduce__(self) -> Tuple[Any, ...]:
        return type(self), (dict(self),)

    # --- Changes -------------------------------------------------------------
    def __setitem__(self, price: float, quantity: float) -> None:
        if self._index is not None and price not in self:
            insort(self._index, (price, self._next_rank), key=_price)
            self._next_rank += 1
        super().__setitem__(price, quantity)

    def __delitem__(self, price: float) -> None:
        super().__delitem__(price)
        if self._index is not None:
            del self._index[bisect_left(self._index, price, key=_price)]

    def pop(self, price: float, *default: Any) -> Any:
        if self._index is not None and price in self:
            del self._index[bisect_left(self._index, price, key=_price)]
        return super().pop(price, *default)

    def popitem(self) -> Tuple[float, float]:
        self._index = None
        return super().popitem()

    def clear(self) -> None:
        self._index = None
        super().clear()

    def setdefault(self, price: float, quantity: Any = None) -> Any:
        self._index = None
        return super().setdefault(price, quantity)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._index = None
        super().update(*args, **kwargs)

    def __ior__(self, other: Any) -> "PriceLevels":  # type: ignore[override,misc]
        self.update(other)
        return self

    # --- Ordered lookups -----------------------------------------------------
    def lowest(self) -> float | None:
        index = self._ordered()
        return index[0][0] if index else None

    def highest(self) -> float | None:
        index = self._ordered()
        return index[-1][0] if index else None

    def ascending(self) -> Iterator[float]:
        return map(_price, self._ordered())

    def descending(self) -> Iterator[float]:
        return map(_price, reversed(self._ordered()))

    def between(self, low: float, high: float) -> List[Tuple[float, float]]:
        """Return the levels priced from ``low`` to ``high``, in the order of the dict.

        Callers add up the quantities, and another order can change the last digit.
        """

        index = self._ordered()
        found = index[bisect_left(index, low, key=_price) : bisect_right(index, high, key=_price)]
        found.sort(key=_rank)
        return [(price, self[price]) for price, _ in found]

    def _ordered(self) -> List[Tuple[float, int]]:
        if self._index is None:
            self._index = sorted(zip(self, range(len(self))))
            self._next_rank = len(self)
        return self._index


@dataclass
class OrderBook:
    symbol: str
    bids: PriceLevels = field(default_factory=PriceLevels)
    asks: PriceLevels = field(default_factory=PriceLevels)
    last_update_id: int | None = None
    _buffer: list[dict[str, Any]] = field(default_factory=list)

    def __setattr__(self, name: str, value: Any) -> None:
        # Accept a plain dict here and in the constructor.
        if name in ("bids", "asks") and not isinstance(value, PriceLevels):
            value = PriceLevels(value)
        super().__setattr__(name, value)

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
        price = self.bids.highest()
        return None if price is None else (price, self.bids[price])

    def best_ask(self) -> Tuple[float, float] | None:
        price = self.asks.lowest()
        return None if price is None else (price, self.asks[price])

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
        self.bids = PriceLevels({price: qty for price, qty in bids if qty > 0})
        self.asks = PriceLevels({price: qty for price, qty in asks if qty > 0})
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
        prices = book.ascending() if side is OrderSide.BUY else book.descending()

        for price in prices:
            if remaining <= 0:
                break
            if limit_price is not None:
                if side is OrderSide.BUY and price > limit_price:
                    break
                if side is OrderSide.SELL and price < limit_price:
                    break
            available = book[price]
            if available <= 0:
                continue
            traded = min(available, remaining)
            fills.append((price, traded))
            remaining -= traded

        for price, traded in fills:
            left = book[price] - traded
            if left > 0:
                book[price] = left
            else:
                book.pop(price)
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


__all__ = ["OrderBook", "OrderBookOutOfSync", "PriceLevels"]
