"""Verify queue-aware sizing responds to depth and inventory load."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import pytest

from core.types import OrderSide
from tests.offline_market import feature_snapshot

config_mod = importlib.import_module("strategy.as.config_v15")
controller_mod = importlib.import_module("strategy.as.controller")

SizingConfig = config_mod.SizingConfig
AvellanedaStoikovV1 = controller_mod.AvellanedaStoikovV1


def _make_controller(inventory: float = 0.0) -> Any:
    ctrl = AvellanedaStoikovV1.__new__(AvellanedaStoikovV1)
    ctrl.inventory_mgr = SimpleNamespace(inventory=inventory, qmax=1.0)
    ctrl.size_decay = "linear"
    ctrl.size_base = 0.01
    ctrl.size_floor = 0.002
    ctrl.inventory_size_kappa = 0.0
    ctrl.inventory_gate_threshold = 2.0
    ctrl.v15_config = SimpleNamespace(
        sizing=SizingConfig.from_mapping({"qahead_ref_multiplier": 1.0, "floor": 0.002})
    )
    return ctrl


def test_queue_factor_limits_size_when_depth_thin() -> None:
    controller = _make_controller()
    snapshot = feature_snapshot(bid_size=0.1, ask_size=1.5)
    sizes, meta = controller._compute_sizes(snapshot)
    assert sizes[OrderSide.BUY] == pytest.approx(0.002)  # floor enforced when queue is thin
    assert meta[OrderSide.BUY]["queue_factor"] == pytest.approx(0.1)


def test_inventory_load_scales_size() -> None:
    controller = _make_controller(inventory=0.5)
    snapshot = feature_snapshot(bid_size=2.0, ask_size=2.0)
    sizes, meta = controller._compute_sizes(snapshot)
    assert sizes[OrderSide.BUY] == pytest.approx(0.005)
    assert meta[OrderSide.BUY]["inventory_factor"] == pytest.approx(0.5)
    assert sizes[OrderSide.SELL] == pytest.approx(0.005)


def test_absent_depth_median_matches_empty_window() -> None:
    controller = _make_controller()
    missing = feature_snapshot(bid_size=0.1, ask_size=0.3, depth_median_bid=None)
    empty = feature_snapshot(bid_size=0.1, ask_size=0.3, depth_median_bid=0.0)
    assert controller._compute_sizes(missing) == controller._compute_sizes(empty)
