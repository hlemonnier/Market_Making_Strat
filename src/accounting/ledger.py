"""Ledger tracking cash, inventory, and fees."""

from __future__ import annotations

from dataclasses import dataclass

from core.types import OrderSide


@dataclass
class Ledger:
    cash: float = 0.0
    position: float = 0.0
    fees_paid: float = 0.0
    notional_traded: float = 0.0

    def apply_fill(self, *, side: OrderSide, price: float, quantity: float, fee: float) -> None:
        notional = abs(price * quantity)
        self.notional_traded += notional
        if side is OrderSide.BUY:
            self.position += quantity
            self.cash -= notional + fee
        else:
            self.position -= quantity
            self.cash += notional - fee
        self.fees_paid += fee


__all__ = ["Ledger"]
