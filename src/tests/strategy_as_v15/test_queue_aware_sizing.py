"""Verify queue-aware sizing responds to depth and inventory load."""
from __future__ import annotations

from types import SimpleNamespace

import importlib
import pytest

from core.types import OrderSide

config_mod = importlib.import_module("strategy.as.config_v15")
controller_mod = importlib.import_module("strategy.as.controller")
features_mod = importlib.import_module("strategy.as.features")

SizingConfig = config_mod.SizingConfig
AvellanedaStoikovV1 = controller_mod.AvellanedaStoikovV1
FeatureSnapshot = features_mod.FeatureSnapshot


def _make_controller(inventory: float = 0.0) -> AvellanedaStoikovV1:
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


def _snapshot(bid_size: float, ask_size: float, depth_bid: float, depth_ask: float) -> FeatureSnapshot:
    return FeatureSnapshot(
        mid=100.0,
        prev_mid=100.0,
        bid=99.9,
        ask=100.1,
        bid_size=bid_size,
        ask_size=ask_size,
        spread=0.2,
        sigma=0.01,
        sigma_p50=0.01,
        ofi_0p5=0.0,
        imbalance=0.5,
        depth_median_bid=depth_bid,
        depth_median_ask=depth_ask,
        mid_velocity=0.0,
        ts=None,
    )


def test_queue_factor_limits_size_when_depth_thin() -> None:
    controller = _make_controller()
    snapshot = _snapshot(bid_size=0.1, ask_size=1.5, depth_bid=1.0, depth_ask=1.0)
    sizes, meta = controller._compute_sizes(snapshot)
    assert sizes[OrderSide.BUY] == pytest.approx(0.002)  # floor enforced when queue is thin
    assert meta[OrderSide.BUY]["queue_factor"] == pytest.approx(0.1)


def test_inventory_load_scales_size() -> None:
    controller = _make_controller(inventory=0.5)
    snapshot = _snapshot(bid_size=2.0, ask_size=2.0, depth_bid=1.0, depth_ask=1.0)
    sizes, meta = controller._compute_sizes(snapshot)
    assert sizes[OrderSide.BUY] == pytest.approx(0.005)
    assert meta[OrderSide.BUY]["inventory_factor"] == pytest.approx(0.5)
    assert sizes[OrderSide.SELL] == pytest.approx(0.005)
