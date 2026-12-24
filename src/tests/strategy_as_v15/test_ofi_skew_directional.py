"""Ensure microstructure skew shifts reservation in the expected direction."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from tests.strategy_contracts import SkewController, SkewParameters, Snapshot

config_mod = importlib.import_module("strategy.as.config_v15")
controller_mod = importlib.import_module("strategy.as.controller")
features_mod = importlib.import_module("strategy.as.features")
quoting_mod = importlib.import_module("strategy.as.quoting")

SkewConfig = config_mod.SkewConfig
AvellanedaStoikovV1 = controller_mod.AvellanedaStoikovV1
FeatureSnapshot = features_mod.FeatureSnapshot
QuoteConfig = quoting_mod.QuoteConfig


def _make_controller(skew_cfg: SkewParameters) -> SkewController:
    ctrl = AvellanedaStoikovV1.__new__(AvellanedaStoikovV1)
    ctrl.tick_size = 0.01
    ctrl.quote_config = QuoteConfig(
        tick_size=0.01,
        lot_size=0.001,
        min_spread_ticks=1,
        max_spread_ticks=10,
        max_shift_ticks=5,
    )
    ctrl.v15_config = SimpleNamespace(skew=skew_cfg)
    return ctrl


def _snapshot(**overrides: object) -> Snapshot:
    defaults: dict[str, object] = dict(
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
    defaults.update(overrides)
    return FeatureSnapshot(**defaults)


def test_ofi_and_imbalance_shift_reservation_symmetrically() -> None:
    cfg = SkewConfig.from_mapping(
        {
            "use_ofi": True,
            "beta_ofi_bps": 0.5,
            "use_imbalance": True,
            "beta_imb_bps": 1.0,
            "max_shift_bps": 3,
        }
    )
    controller = _make_controller(cfg)
    reservation = 100.0

    bullish_snapshot = _snapshot(ofi_0p5=1.0, imbalance=0.8)
    shifted_up = controller._apply_microstructure_skew(
        reservation=reservation, snapshot=bullish_snapshot
    )
    bullish_shift = shifted_up - reservation
    # (0.5 * 1.0 + 1.0 * 0.3) bps of 100
    assert bullish_shift == pytest.approx(0.008)

    bearish_snapshot = _snapshot(ofi_0p5=-1.0, imbalance=0.2)
    shifted_down = controller._apply_microstructure_skew(
        reservation=reservation, snapshot=bearish_snapshot
    )
    bearish_shift = shifted_down - reservation
    assert bearish_shift < 0
    assert pytest.approx(bearish_shift, abs=1e-9) == -bullish_shift


def test_skew_respects_shift_caps() -> None:
    cfg = SkewConfig.from_mapping(
        {
            "use_ofi": True,
            "beta_ofi_bps": 5.0,
            "use_imbalance": False,
            "beta_imb_bps": 0.0,
            "max_shift_bps": 1,
        }
    )
    controller = _make_controller(cfg)
    controller.quote_config.max_shift_ticks = 2
    reservation = 100.0
    snapshot = _snapshot(ofi_0p5=1.0)
    shifted = controller._apply_microstructure_skew(reservation=reservation, snapshot=snapshot)
    assert shifted == pytest.approx(reservation + controller.tick_size)
