"""Exercise advanced kill-switch triggers for strategy V1.5."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import Literal

from core.types import Fill, OrderSide
from tests.strategy_contracts import Inventory

config_mod = importlib.import_module("strategy.as.config_v15")
inventory_mod = importlib.import_module("strategy.as.inventory")

KillSwitchV15Config = config_mod.KillSwitchV15Config
InventoryManager = inventory_mod.InventoryManager
KillSwitchConfig = inventory_mod.KillSwitchConfig


def _make_manager() -> Inventory:
    base = KillSwitchConfig(max_drawdown_usd=1_000_000.0, max_sigma_p99=1.0, max_cancels_per_min=3)
    adv = KillSwitchV15Config.from_mapping(
        {
            "maker_share_min_pct": 60,
            "dd_usd": -500,
            "sigma_p99": 0.02,
            "cancels_per_min_max": 3,
            "tox_bps_500ms": -1.5,
            "cooldown_s": 60,
        }
    )
    return InventoryManager(qmax=1.0, kill_switch=base, advanced=adv)


def _fill(liquidity: Literal["maker", "taker"], *, ts: datetime) -> Fill:
    return Fill(
        order_id="order",
        symbol="BTCUSDC",
        venue="binance",
        side=OrderSide.BUY,
        price=100.0,
        quantity=0.01,
        fee=0.0,
        liquidity=liquidity,
        ts_event=ts,
        ts_ingest=ts,
    )


def test_individual_kill_switch_triggers() -> None:
    now = datetime.now(timezone.utc)

    mgr = _make_manager()
    mgr.record_fill(_fill("taker", ts=now))
    assert mgr.kill_switch_triggered(sigma=0.01, now=now + timedelta(seconds=1))
    assert mgr.kill_switch_reason() == "maker_share"

    mgr = _make_manager()
    for i in range(4):
        mgr.record_cancel(now + timedelta(seconds=i))
    assert mgr.kill_switch_triggered(sigma=0.0, now=now + timedelta(seconds=5))
    assert mgr.kill_switch_reason() == "cancels"

    mgr = _make_manager()
    mgr.max_equity = 1_000.0
    mgr.cash = -600.0
    mgr.check_drawdown(mid=None)
    assert mgr.kill_switch_triggered(sigma=0.0, now=now)
    assert mgr.kill_switch_reason() == "drawdown"

    mgr = _make_manager()
    assert mgr.kill_switch_triggered(sigma=0.03, now=now)
    assert mgr.kill_switch_reason() == "sigma"

    mgr = _make_manager()
    mgr.record_toxicity(now, -2.0)
    assert mgr.kill_switch_triggered(sigma=0.0, now=now + timedelta(seconds=1))
    assert mgr.kill_switch_reason() == "toxicity"


def test_kill_switch_cooldown_holds_until_expiry() -> None:
    now = datetime.now(timezone.utc)
    mgr = _make_manager()
    assert mgr.kill_switch_triggered(sigma=0.05, now=now)
    assert mgr.kill_switch_reason() == "sigma"
    assert mgr.kill_switch_triggered(sigma=0.0, now=now + timedelta(seconds=10))
    assert mgr.kill_switch_reason() == "sigma"
    assert not mgr.kill_switch_triggered(sigma=0.0, now=now + timedelta(seconds=120))
