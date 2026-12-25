from core.config import Settings
from simulator.rules import PaperRules


def test_tif_configuration_matches_paper_rules():
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    rules = PaperRules.from_settings(settings, symbol="BTCUSDC")
    assert {"DAY", "IOC", "FOK"} == rules.tif_allowed
    assert rules.queue_model == "hazard"
