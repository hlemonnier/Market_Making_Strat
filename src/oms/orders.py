"""Order creation."""

from __future__ import annotations

import uuid
from typing import Iterable

from core.clock import Clock, LiveClock
from core.types import Order, OrderSide, OrderType


class OrderManager:
    """Create orders for one symbol with a time in force that its venue allows."""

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

    def create(
        self,
        *,
        side: OrderSide,
        quantity: float,
        price: float,
        client_id: str,
        order_type: OrderType = OrderType.LIMIT,
        tif: str = "DAY",
        run_id: str | None = None,
    ) -> Order:
        tif_value = tif.upper()
        if self.allowed_tifs is not None and tif_value not in self.allowed_tifs:
            raise ValueError(
                f"TIF '{tif}' is not allowed; permitted values: {sorted(self.allowed_tifs)}"
            )

        # The venue acknowledges the order. Marking it here would hide placement latency.
        return Order(
            order_id=str(uuid.uuid4()),
            client_id=client_id,
            symbol=self.symbol,
            venue=self.venue,
            side=side,
            type=order_type,
            price=price,
            quantity=quantity,
            ts_created=self.clock.now(),
            tif=tif_value,
            run_id=run_id,
        )


__all__ = ["OrderManager"]
