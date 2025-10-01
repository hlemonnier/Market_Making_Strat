import pytest

from core.config import Settings
from core.types import OrderSide, OrderType
from oms.risk import RiskManager
from simulator.rules import PaperRules


def test_risk_manager_quantises_and_validates_notional():
    risk = RiskManager(
        lot_size=0.01,
        tick_size=0.1,
        min_notional=10.0,
        max_inventory=5.0,
        min_notional_buffer=1.0,
        maker_fee_bps=1.0,
        taker_fee_bps=5.0,
    )

    price, qty = risk.validate(
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        price=100.04,
        quantity=0.123,
    )
    assert price == 100.0
    assert qty == 0.12

    with pytest.raises(ValueError):
        risk.validate(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            price=None,
            quantity=0.02,
            reference_price=100.0,
        )

    with pytest.raises(ValueError):
        risk.validate(
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            price=99.9,
            quantity=0.05,
        )


def test_tif_configuration_matches_paper_rules():
    settings = Settings.load("binance_spot", symbol="BTCUSDT")
    rules = PaperRules.from_settings(settings, symbol="BTCUSDT")
    assert {"DAY", "IOC", "FOK"} == rules.tif_allowed
