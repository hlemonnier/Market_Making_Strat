"""Tests for inventory manager gates and kill switch logic."""

from __future__ import annotations

import importlib
from datetime import datetime, timezone

from core.types import Fill, OrderSide

inventory_mod = importlib.import_module("strategy.as.inventory")
InventoryManager = inventory_mod.InventoryManager
KillSwitchConfig = inventory_mod.KillSwitchConfig
KillSwitchV15Config = importlib.import_module("strategy.as.config_v15").KillSwitchV15Config


def _make_fill(side: OrderSide, quantity: float, price: float = 100.0) -> Fill:
    return Fill(
        order_id="test-order",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=side,
        price=price,
        quantity=quantity,
        fee=0.0,
        liquidity="maker",
        ts_event=datetime.now(timezone.utc),
        ts_ingest=datetime.now(timezone.utc),
        source="unit-test",
    )


def test_side_allowed_blocks_direction_beyond_qmax() -> None:
    manager = InventoryManager(
        qmax=0.1,
        kill_switch=KillSwitchConfig(
            max_drawdown_usd=1_000.0, max_sigma_p99=1.0, max_cancels_per_min=1000
        ),
    )
    assert manager.side_allowed(OrderSide.BUY)
    assert manager.side_allowed(OrderSide.SELL)

    manager.record_fill(_make_fill(OrderSide.BUY, 0.1))
    assert not manager.side_allowed(OrderSide.BUY)
    assert manager.side_allowed(OrderSide.SELL)

    manager.record_fill(_make_fill(OrderSide.SELL, 0.2))
    assert manager.side_allowed(OrderSide.BUY)
    assert not manager.side_allowed(OrderSide.SELL)


def test_kill_switch_triggers_on_sigma_and_cancels() -> None:
    cfg = KillSwitchConfig(max_drawdown_usd=1_000.0, max_sigma_p99=0.02, max_cancels_per_min=2)
    adv_cfg = KillSwitchV15Config.from_mapping(
        {
            "sigma_p99": 0.02,
            "cancels_per_min_max": 2,
            "maker_share_min_pct": 0,
            "dd_usd": -1_000,
            "tox_bps_500ms": -10,
            "cooldown_s": 1,
        }
    )
    manager = InventoryManager(qmax=1.0, kill_switch=cfg, advanced=adv_cfg)

    assert not manager.kill_switch_triggered(sigma=0.01)
    assert manager.kill_switch_triggered(sigma=0.05)

    manager.reset()
    now = datetime.now(timezone.utc)
    manager.record_cancel(now)
    manager.record_cancel(now)
    manager.record_cancel(now)
    assert manager.kill_switch_triggered(sigma=0.0, now=now)
