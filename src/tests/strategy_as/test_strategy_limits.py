"""Configured strategy limits must bind.

Failure modes covered:
- the looser of the two cancel limits applies, so the configured one never does
- a missing v1.5 section disables the cancel limit
- a quote can carry the position past qmax
"""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from core.types import OrderSide

inventory_mod = importlib.import_module("strategy.as.inventory")
config_mod = importlib.import_module("strategy.as.config_v15")
controller_mod = importlib.import_module("strategy.as.controller")
FeatureSnapshot = importlib.import_module("strategy.as.features").FeatureSnapshot


@pytest.mark.parametrize("advanced", [None, {"cancels_per_min_max": 800}])
def test_the_stricter_cancel_limit_applies(advanced: dict[str, Any] | None) -> None:
    manager = inventory_mod.InventoryManager(
        qmax=1.0,
        kill_switch=inventory_mod.KillSwitchConfig(
            max_drawdown_usd=1e6, max_sigma_p99=1.0, max_cancels_per_min=600
        ),
        advanced=(
            config_mod.KillSwitchV15Config.from_mapping(advanced) if advanced is not None else None
        ),
    )
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i in range(700):
        manager.record_cancel(now + timedelta(milliseconds=i))
    assert manager.kill_switch_triggered(sigma=0.0, now=now + timedelta(seconds=1))
    assert manager.kill_switch_reason() == "cancels"


@pytest.mark.parametrize("inventory", [0.099, -0.099])
def test_quote_sizes_stop_at_qmax(inventory: float) -> None:
    controller = controller_mod.AvellanedaStoikovV1.__new__(controller_mod.AvellanedaStoikovV1)
    controller.inventory_mgr = SimpleNamespace(inventory=inventory, qmax=0.1)
    controller.size_decay = "linear"
    controller.size_base = 0.01
    controller.size_floor = 0.002
    controller.inventory_size_kappa = 0.0
    controller.inventory_gate_threshold = 2.0
    controller.v15_config = SimpleNamespace(sizing=config_mod.SizingConfig.from_mapping({}))
    snapshot = FeatureSnapshot(
        mid=100.0,
        prev_mid=100.0,
        bid=99.9,
        ask=100.1,
        bid_size=1.0,
        ask_size=1.0,
        spread=0.2,
        sigma=0.01,
        sigma_p50=0.01,
        ofi_0p5=0.0,
        imbalance=0.5,
        depth_median_bid=1.0,
        depth_median_ask=1.0,
        mid_velocity=0.0,
        ts=None,
    )
    sizes, _ = controller._compute_sizes(snapshot)
    assert inventory + sizes[OrderSide.BUY] <= 0.1 + 1e-12
    assert inventory - sizes[OrderSide.SELL] >= -0.1 - 1e-12
