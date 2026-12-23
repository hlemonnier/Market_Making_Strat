"""Risk checks applied before routing orders."""

from __future__ import annotations

from core.types import OrderSide, OrderType
from core.utils import quantize


class RiskManager:
    """Validate orders against symbol limits and simple inventory constraints."""

    def __init__(
        self,
        *,
        lot_size: float,
        tick_size: float,
        min_notional: float,
        max_inventory: float,
        min_notional_buffer: float,
        maker_fee_bps: float,
        taker_fee_bps: float,
        enforce_bands: bool = False,
    ) -> None:
        self.lot_size = lot_size or 1e-12
        self.tick_size = tick_size or 1e-12
        self.min_notional = min_notional or 0.0
        self.max_inventory = max_inventory if max_inventory > 0 else float("inf")
        self.min_notional_buffer = min_notional_buffer
        self.maker_fee_bps = maker_fee_bps
        self.taker_fee_bps = taker_fee_bps
        self.enforce_bands = enforce_bands
        self.inventory = 0.0

    def validate(
        self,
        *,
        side: OrderSide,
        order_type: OrderType,
        price: float | None,
        quantity: float,
        reference_price: float | None = None,
        open_quantity: float = 0.0,
    ) -> tuple[float | None, float]:
        """Quantise and validate price/size against venue constraints.

        ``open_quantity`` is what open orders on the same side may still add.
        """

        qty = quantize(quantity, self.lot_size)
        if qty <= 0:
            raise ValueError("Quantity must be positive after lot-size rounding")

        # Round away from the market so the limit is never worse than requested.
        px = (
            quantize(price, self.tick_size, up=side is OrderSide.SELL)
            if price is not None
            else None
        )
        effective_price = px if order_type is not OrderType.MARKET else reference_price
        if effective_price is None:
            raise ValueError("Market orders require a reference price for notional checks")

        notional = effective_price * qty
        min_notional_required = self.min_notional * (self.min_notional_buffer or 1.0)
        if notional < min_notional_required:
            raise ValueError("Order notional below venue minimum")

        # Only the side that grows the position is capped, so it can always be reduced.
        exposure = self.inventory if side is OrderSide.BUY else -self.inventory
        if exposure + open_quantity + qty > self.max_inventory + 1e-12:
            raise ValueError("Inventory cap breached")

        # price band checks to be implemented when enforce_bands is True

        return px, qty

    def apply_fill(self, *, side: OrderSide, quantity: float) -> float:
        """Update inventory after a fill and return the new level."""

        if side is OrderSide.BUY:
            self.inventory += quantity
        else:
            self.inventory -= quantity
        return self.inventory

    def fee(self, *, price: float, quantity: float, liquidity: str) -> float:
        notional = price * quantity
        bps = self.maker_fee_bps if liquidity == "maker" else self.taker_fee_bps
        return notional * bps / 10_000


__all__ = ["RiskManager"]
