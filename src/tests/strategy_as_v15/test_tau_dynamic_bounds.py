"""Check dynamic tau computation clamps and reacts to sigma/inventory."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from tests.strategy_contracts import Snapshot, TauController

config_mod = importlib.import_module("strategy.as.config_v15")
controller_mod = importlib.import_module("strategy.as.controller")
features_mod = importlib.import_module("strategy.as.features")

TauConfig = config_mod.TauConfig
AvellanedaStoikovV1 = controller_mod.AvellanedaStoikovV1
FeatureSnapshot = features_mod.FeatureSnapshot


def _make_controller(ttl_ms: float = 5000.0, inventory: float = 0.0) -> TauController:
    ctrl = AvellanedaStoikovV1.__new__(AvellanedaStoikovV1)
    ctrl.v15_config = SimpleNamespace(
        tau=TauConfig.from_mapping(
            {
                "enable": True,
                "base_s": 2.0,
                "sigma_target": "p50",
                "lambda_inv": 0.6,
                "min_s": 0.3,
            }
        )
    )
    ctrl.inventory_mgr = SimpleNamespace(inventory=inventory, qmax=0.1)
    ctrl.tau = 2.0
    ctrl.ttl_ms = ttl_ms
    ctrl.config = {}
    ctrl._tau_effective = ctrl.tau
    return ctrl


def _snapshot(sigma: float, sigma_p50: float) -> Snapshot:
    return FeatureSnapshot(
        mid=100.0,
        prev_mid=100.0,
        bid=None,
        ask=None,
        bid_size=None,
        ask_size=None,
        spread=None,
        sigma=sigma,
        sigma_p50=sigma_p50,
        ofi_0p5=0.0,
        imbalance=None,
        depth_median_bid=None,
        depth_median_ask=None,
        mid_velocity=None,
        ts=None,
    )


def test_tau_scales_with_sigma_and_inventory() -> None:
    controller = _make_controller()
    snap_base = _snapshot(sigma=0.01, sigma_p50=0.01)
    tau_base = controller._compute_tau(snapshot=snap_base)
    assert tau_base == pytest.approx(2.0)
    assert controller.config["params"]["tau_effective"] == pytest.approx(tau_base)

    snap_high_sigma = _snapshot(sigma=0.04, sigma_p50=0.01)
    tau_high_sigma = controller._compute_tau(snapshot=snap_high_sigma)
    assert tau_high_sigma == pytest.approx(0.5)

    controller.inventory_mgr.inventory = 0.1  # |q| == Qmax
    snap_inventory = _snapshot(sigma=0.01, sigma_p50=0.01)
    tau_inventory = controller._compute_tau(snapshot=snap_inventory)
    assert tau_inventory < tau_base
    assert tau_inventory == pytest.approx(0.8)


def test_tau_clamped_to_ttl_and_minimum() -> None:
    controller = _make_controller(ttl_ms=800.0)
    snap_low_vol = _snapshot(sigma=0.001, sigma_p50=0.001)
    tau_low_vol = controller._compute_tau(snapshot=snap_low_vol)
    assert tau_low_vol == pytest.approx(0.8)

    controller = _make_controller(ttl_ms=5000.0)
    snap_extreme_vol = _snapshot(sigma=1.0, sigma_p50=0.01)
    tau_extreme = controller._compute_tau(snapshot=snap_extreme_vol)
    assert tau_extreme == pytest.approx(0.3)
