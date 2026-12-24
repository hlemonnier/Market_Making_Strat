"""Queue positions driven by the trades of the market."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from core.types import Order, OrderSide

_EPS = 1e-12


class TapeQueue:
    """Fill passive orders when the market's own trades reach them.

    An order joins behind the quantity displayed at its price. Sales at that price use up
    the queue first and the order next, and a trade at a worse price means that the whole
    level was cleared. Cancelled quantity is not identified in the data: the queue only
    drops below its traded size when the level displays less than what was ahead, which
    assumes that others cancel behind us and keeps fills on the cautious side.
    """

    def __init__(self) -> None:
        # None: the level is not visible, so the length of its queue is unknown.
        self._ahead: Dict[str, float | None] = {}

    def join(self, order: Order, displayed: float | None) -> None:
        self._ahead[order.order_id] = displayed

    def leave(self, order_id: str) -> None:
        self._ahead.pop(order_id, None)

    def ahead(self, order_id: str) -> float | None:
        return self._ahead.get(order_id)

    def observe(self, order: Order, displayed: float | None) -> None:
        """Take the quantity now displayed at the price of ``order`` into account."""

        if displayed is None or order.order_id not in self._ahead:
            return
        ahead = self._ahead[order.order_id]
        self._ahead[order.order_id] = displayed if ahead is None else min(ahead, displayed)

    def trade(
        self,
        orders: Iterable[Order],
        *,
        price: float,
        quantity: float,
        aggressor: OrderSide | None,
    ) -> List[Tuple[Order, float]]:
        """Return the quantity that one trade fills in each order, best price first."""

        fills: List[Tuple[Order, float]] = []
        filled_here = 0.0
        for order in sorted(orders, key=_priority):
            if traded_through(order, price):
                fills.append((order, order.remaining))
                continue
            if order.order_id not in self._ahead:
                continue
            if abs(price - order.price) > _EPS or aggressor in (None, order.side):
                continue
            ahead = self._ahead[order.order_id]
            if ahead is None:
                continue
            self._ahead[order.order_id] = max(ahead - quantity, 0.0)
            filled = min(order.remaining, quantity - ahead - filled_here)
            if filled > _EPS:
                filled_here += filled
                fills.append((order, filled))
        return fills


def traded_through(order: Order, price: float) -> bool:
    """Tell whether the market traded at a price worse than the one ``order`` offered."""

    if order.side is OrderSide.BUY:
        return price < order.price - _EPS
    return price > order.price + _EPS


def _priority(order: Order) -> float:
    return -order.price if order.side is OrderSide.BUY else order.price


__all__ = ["TapeQueue", "traded_through"]
