"""Validate 500ms toxicity computation feeding the kill-switch."""

from __future__ import annotations

import importlib
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Protocol

import pytest

from core.config import Settings
from core.eventbus import EventBus
from core.types import OrderSide
from simulator.rules import PaperRules
from tests.offline_market import SYMBOL, VENUE

controller_mod = importlib.import_module("strategy.as.controller")
inventory_mod = importlib.import_module("strategy.as.inventory")

AvellanedaStoikovV1 = controller_mod.AvellanedaStoikovV1
PendingToxicity = controller_mod.PendingToxicity
InventoryManager = inventory_mod.InventoryManager
KillSwitchConfig = inventory_mod.KillSwitchConfig


class ToxicityTracker(Protocol):
    _toxicity_samples: deque[tuple[datetime, float]]

    def metrics_snapshot(self, now: datetime | None = None) -> dict[str, float | str | None]: ...


class ToxicityController(Protocol):
    _pending_toxicity: deque[object]
    inventory_mgr: ToxicityTracker

    def _evaluate_pending_toxicity(self, *, now: datetime) -> None: ...


class DummyFeatures:
    def __init__(self, mids: dict[datetime, float]) -> None:
        self._mids = mids

    def mid_at(self, ts: datetime) -> float | None:
        return self._mids.get(ts)


def _make_controller(mids: dict[datetime, float]) -> ToxicityController:
    ctrl = AvellanedaStoikovV1.__new__(AvellanedaStoikovV1)
    ctrl.inventory_mgr = InventoryManager(
        qmax=1.0,
        kill_switch=KillSwitchConfig(
            max_drawdown_usd=10_000.0, max_sigma_p99=1.0, max_cancels_per_min=1000
        ),
    )
    ctrl.features = DummyFeatures(mids)
    ctrl._pending_toxicity = deque()
    return ctrl


def test_toxicity_bps_signs_follow_quote_side() -> None:
    ts_fill = datetime(2023, 1, 1, tzinfo=timezone.utc)
    ts_eval_buy = ts_fill + timedelta(milliseconds=500)
    ts_eval_sell = ts_fill + timedelta(milliseconds=600)
    mids = {
        ts_fill: 100.0,
        ts_eval_buy: 101.0,
        ts_eval_sell: 102.0,
    }
    controller = _make_controller(mids)

    controller._pending_toxicity.append(
        PendingToxicity(
            ts_fill=ts_fill,
            ts_eval=ts_eval_buy,
            side=OrderSide.BUY,
            price=100.0,
            mid_at_fill=100.0,
            order_id="1",
            quantity=0.01,
        )
    )
    controller._pending_toxicity.append(
        PendingToxicity(
            ts_fill=ts_fill,
            ts_eval=ts_eval_sell,
            side=OrderSide.SELL,
            price=101.0,
            mid_at_fill=None,
            order_id="2",
            quantity=0.01,
        )
    )

    controller._evaluate_pending_toxicity(now=ts_eval_sell + timedelta(milliseconds=10))
    samples = [value for _, value in controller.inventory_mgr._toxicity_samples]
    assert samples[0] == pytest.approx(100.0)
    assert samples[1] == pytest.approx(-100.0)

    metrics = controller.inventory_mgr.metrics_snapshot(now=ts_eval_sell + timedelta(seconds=1))
    assert metrics["toxic_bps_500ms_mean"] == pytest.approx(0.0)


def test_the_report_finds_the_session_toxicity() -> None:
    settings = Settings.load(VENUE, symbol=SYMBOL)
    controller = AvellanedaStoikovV1(
        settings=settings,
        rules=PaperRules.from_settings(settings, symbol=SYMBOL),
        bus=EventBus(),
        repo=None,
        config={},
    )
    controller.inventory_mgr.record_toxicity(datetime(2023, 1, 1, tzinfo=timezone.utc), -3.0)
    # The report only reads the first level of these metrics.
    assert controller.metrics_snapshot()["toxic_bps_500ms_session_mean"] == -3.0
