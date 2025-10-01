"""Inventory tracking and kill-switch logic."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

from core.types import Fill, OrderSide


@dataclass(slots=True)
class KillSwitchConfig:
    max_drawdown_usd: float
    max_sigma_p99: float
    max_cancels_per_min: int


class InventoryManager:
    """Track inventory, realized PnL et bornes de risque simples."""

    def __init__(
        self,
        *,
        qmax: float,
        kill_switch: KillSwitchConfig,
    ) -> None:
        self.qmax = max(qmax, 1e-9)
        self.kill_switch_cfg = kill_switch
        self.inventory = 0.0
        self.cash = 0.0
        self.max_equity = 0.0
        self.cancel_timestamps: deque[datetime] = deque()
        self._killswitched = False

    def reset(self) -> None:
        self.inventory = 0.0
        self.cash = 0.0
        self.max_equity = 0.0
        self.cancel_timestamps.clear()
        self._killswitched = False

    def record_fill(self, fill: Fill) -> None:
        qty = fill.quantity
        if fill.side is OrderSide.BUY:
            self.inventory += qty
            self.cash -= fill.price * qty + fill.fee
        else:
            self.inventory -= qty
            self.cash += fill.price * qty - fill.fee

    def equity(self, mid: float | None) -> float:
        if mid is None:
            return self.cash
        return self.cash + self.inventory * mid

    def check_drawdown(self, mid: float | None) -> None:
        equity = self.equity(mid)
        self.max_equity = max(self.max_equity, equity)
        drawdown = self.max_equity - equity
        if drawdown > self.kill_switch_cfg.max_drawdown_usd:
            self._killswitched = True

    def record_cancel(self, ts: datetime) -> None:
        window = timedelta(minutes=1)
        self.cancel_timestamps.append(ts)
        while self.cancel_timestamps and ts - self.cancel_timestamps[0] > window:
            self.cancel_timestamps.popleft()
        if len(self.cancel_timestamps) > self.kill_switch_cfg.max_cancels_per_min:
            self._killswitched = True

    def kill_switch_triggered(self, *, sigma: float) -> bool:
        if self._killswitched:
            return True
        if sigma > self.kill_switch_cfg.max_sigma_p99:
            self._killswitched = True
            return True
        if abs(self.inventory) >= self.qmax:
            return False  # gating handled separately but not kill switch
        return False

    def side_allowed(self, side: OrderSide) -> bool:
        if side is OrderSide.BUY and self.inventory >= self.qmax:
            return False
        if side is OrderSide.SELL and self.inventory <= -self.qmax:
            return False
        return True


__all__ = ["InventoryManager", "KillSwitchConfig"]
