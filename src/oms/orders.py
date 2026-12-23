"""Order lifecycle helpers."""

from __future__ import annotations

import itertools
import uuid
from typing import Iterable

from core.clock import Clock, LiveClock
from core.types import Order, OrderSide, OrderStatus, OrderType


class OrderManager:
    """Keep track of in-flight orders and provide lifecycle helpers."""

    def __init__(
        self,
        *,
        venue: str,
        symbol: str,
        allowed_tifs: Iterable[str] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.clock = clock or LiveClock()
        self.venue = venue
        self.symbol = symbol
        self.allowed_tifs = {tif.upper() for tif in allowed_tifs} if allowed_tifs else None
        self._id_iter = itertools.count(1)
        self._orders: dict[str, Order] = {}

    def create(
        self,
        *,
        side: OrderSide,
        quantity: float,
        price: float,
        order_type: OrderType = OrderType.LIMIT,
        tif: str = "DAY",
        stop_price: float | None = None,
        trigger_side: str | None = None,
        run_id: str | None = None,
        client_id: str | None = None,
    ) -> Order:
        tif_value = tif.upper()
        if self.allowed_tifs is not None and tif_value not in self.allowed_tifs:
            raise ValueError(
                f"TIF '{tif}' is not allowed; permitted values: {sorted(self.allowed_tifs)}"
            )

        client_label = client_id or f"{self.symbol}-{next(self._id_iter)}"
        order = Order(
            order_id=str(uuid.uuid4()),
            client_id=client_label,
            symbol=self.symbol,
            venue=self.venue,
            side=side,
            type=order_type,
            price=price,
            quantity=quantity,
            ts_created=self.clock.now(),
            tif=tif_value,
            stop_price=stop_price,
            trigger_side=trigger_side,
            run_id=run_id,
        )
        # The venue acknowledges the order. Marking it here would hide placement latency.
        self._orders[order.order_id] = order
        return order

    def register(self, order: Order) -> None:
        """Register an externally created order (e.g. after deserialisation)."""

        self._orders[order.order_id] = order

    def get(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def cancel(self, order_id: str) -> Order | None:
        order = self._orders.get(order_id)
        if order and order.status not in {OrderStatus.CANCELLED, OrderStatus.FILLED}:
            order.mark_cancelled()
        return order

    def working(self) -> list[Order]:
        return [
            order
            for order in self._orders.values()
            if order.status in {OrderStatus.WORKING, OrderStatus.PARTIAL}
        ]

    def open_orders(self) -> Iterable[Order]:
        return (
            order
            for order in self._orders.values()
            if order.status not in {OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED}
        )


__all__ = ["OrderManager"]
