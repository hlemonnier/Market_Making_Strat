"""Tests for inventory manager gates and kill switch logic."""

from __future__ import annotations

import importlib

from core.types import OrderSide
from tests.offline_market import make_fill

inventory_mod = importlib.import_module("strategy.as.inventory")
InventoryManager = inventory_mod.InventoryManager
KillSwitchConfig = inventory_mod.KillSwitchConfig


def test_side_allowed_blocks_direction_beyond_qmax() -> None:
    manager = InventoryManager(
        qmax=0.1,
        kill_switch=KillSwitchConfig(
            max_drawdown_usd=1_000.0, max_sigma_p99=1.0, max_cancels_per_min=1000
        ),
    )
    assert manager.side_allowed(OrderSide.BUY)
    assert manager.side_allowed(OrderSide.SELL)

    manager.record_fill(make_fill(OrderSide.BUY, 0.1))
    assert not manager.side_allowed(OrderSide.BUY)
    assert manager.side_allowed(OrderSide.SELL)

    manager.record_fill(make_fill(OrderSide.SELL, 0.2))
    assert manager.side_allowed(OrderSide.BUY)
    assert not manager.side_allowed(OrderSide.SELL)
