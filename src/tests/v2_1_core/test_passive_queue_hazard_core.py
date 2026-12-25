from core.config import Settings
from simulator.queue_model.hazard import HazardQueueModel
from simulator.rules import PaperRules


def test_rates_follow_the_features_within_their_bounds():
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    queue = HazardQueueModel(
        symbol="BTCUSDC",
        tick_size=0.01,
        lot_size=0.0001,
        dt_seconds=0.05,
        config=PaperRules.from_settings(settings, symbol="BTCUSDC").hazard,
    )
    base = {"delta": 1.0, "spread": 1.0, "depth_lvl": 2.0, "depth_side": 4.0}
    base |= {"ofi": 0.0, "imbalance": 0.5, "sigma": 0.01, "tod": 0.25}

    def rates(**changed: float) -> tuple[float, float]:
        return queue._compute_rates(base | changed)

    assert rates(delta=0.0)[0] > rates(delta=1.0)[0] > rates(delta=3.0)[0]
    assert rates(spread=3.0)[0] > rates(spread=1.0)[0]
    assert rates(imbalance=0.8)[0] > rates(imbalance=0.2)[0]
    assert rates(delta=100.0)[0] == queue.rho_min
    assert rates(depth_side=1e30)[1] == queue.rho_max
