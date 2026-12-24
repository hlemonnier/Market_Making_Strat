"""Volatility, risk aversion and stored parameters must describe the market of the moment.

Failure modes covered:
- volatility depends on how often the market is quoted
- calibration leaves the inventory without any effect on the quotes
- parameters load before the first price, or come from after the replayed session
- quotes are priced on the market from before the parameters were loaded
- the EV gate forgets the maker fee, or refuses the order that closes a position
"""

from __future__ import annotations

import importlib
import math
import random
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from core.clock import ReplayClock
from core.eventbus import EventBus
from core.gamma import gamma_for_inventory_shift
from core.types import OrderSide
from core.volatility import SampledVolatility
from simulator.rules import PaperRules
from tests.offline_market import (
    SYMBOL,
    T0,
    VENUE,
    MemoryRepository,
    Settings,
    bbo,
    without_hazard_fit,
)

controller_mod = importlib.import_module("strategy.as.controller")
quoting = importlib.import_module("strategy.as.quoting")


@pytest.mark.parametrize("quotes_per_second", [1, 10, 100])
def test_volatility_does_not_depend_on_the_quote_rate(quotes_per_second: int) -> None:
    rng = random.Random(3)
    sigma, price = 2e-4, 60_000.0
    volatility = SampledVolatility(half_life_s=600.0)
    for i in range(1_500 * quotes_per_second):
        volatility.update(T0 + timedelta(seconds=i / quotes_per_second), price)
        price *= math.exp(rng.gauss(0.0, sigma / math.sqrt(quotes_per_second)))
    assert volatility.value == pytest.approx(sigma, rel=0.1)


def test_volatility_is_unbiased_from_the_first_interval() -> None:
    volatility = SampledVolatility(half_life_s=60.0)
    volatility.update(T0, 100.0)
    assert volatility.value == 0.0
    volatility.update(T0 + timedelta(seconds=4), 100.0 * math.exp(0.001))
    assert volatility.value == pytest.approx(0.001 / 2)


def _controller(repo: MemoryRepository, **config: Any) -> Any:
    settings = Settings.load(VENUE, symbol=SYMBOL)
    clock = ReplayClock()
    return controller_mod.AvellanedaStoikovV1(
        settings=settings,
        rules=PaperRules.from_settings(settings, symbol=SYMBOL),
        bus=EventBus(),
        repo=repo,
        config={
            "risk": {"qmax": 0.1},
            "fees": {"maker_bps": 0.2, "taker_bps": 0.2, "min_total_bps": 1.0},
            "autocal": {"ticks_target": 100},
            "quote": {"max_shift_ticks": 1_000, "max_spread_ticks": 5_000},
            **config,
        },
        clock=clock,
    )


def _params(minutes: float, sigma: float) -> dict[str, Any]:
    ts = T0 + timedelta(minutes=minutes)
    return {"ts": ts, "gamma": 1e-7, "tau": 1.5, "sigma": sigma, "spread_scale": 1.0}


@pytest.mark.asyncio
async def test_calibration_moves_the_price_by_its_target_at_qmax(monkeypatch) -> None:
    without_hazard_fit(monkeypatch)
    repo = MemoryRepository()
    repo.params = [_params(-5, 1e-4), _params(60, 5e-3)]  # The second one is from the future.
    controller = _controller(repo)
    await controller.bootstrap()
    default_gamma = controller.gamma
    await controller.clock.advance(T0)
    await controller._step()
    assert controller.gamma == default_gamma  # No price yet, so nothing to calibrate on.

    await controller._on_market_data(bbo(59_999.99, 60_000.01))
    await controller._step()
    sigma_abs = 1e-4 * 60_000
    shift = 60_000 - quoting.reservation_price(
        mid=60_000,
        inventory=0.1,
        gamma=controller.gamma,
        sigma_abs=sigma_abs,
        tau=1.5,
        config=controller.quote_config,
    )
    assert shift == pytest.approx(100 * 0.01)

    # A replay keeps the parameters that were in force when it started.
    before = controller.gamma
    await controller.clock.advance(T0 + timedelta(minutes=90))
    await controller._step()
    assert controller.gamma == before


@pytest.mark.asyncio
async def test_quotes_follow_a_move_during_the_parameter_query(monkeypatch) -> None:
    without_hazard_fit(monkeypatch)
    repo = MemoryRepository()
    controller = _controller(repo)

    async def slow_query(symbol: str, **_: Any) -> None:
        await controller._on_market_data(bbo(59_899.99, 59_900.01))

    monkeypatch.setattr(repo, "latest_mm_params", slow_query)
    await controller.clock.advance(T0)
    await controller._on_market_data(bbo(59_999.99, 60_000.01))
    await controller._step()
    prices = [active.price for active in controller.router._active.values()]
    assert prices and all(abs(price - 59_900) <= 50.01 for price in prices)


def test_gamma_inverts_the_inventory_shift() -> None:
    gamma = gamma_for_inventory_shift(shift=2.0, inventory=0.1, sigma_abs=8.0, tau=1.8)
    assert 0.1 * gamma * 8.0**2 * 1.8 == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_ev_gate_counts_the_fee_but_lets_a_position_close(monkeypatch) -> None:
    without_hazard_fit(monkeypatch)
    # Half of 1 bps is captured per fill, and 0.2 bps goes to the fee.
    for threshold, quoted in ((0.29, {"BUY", "SELL"}), (0.31, set())):
        controller = _controller(
            MemoryRepository(), ev={"place_min_bps": threshold}, vol={"floor": 1e-6}
        )
        await controller.clock.advance(T0)
        await controller._on_market_data(bbo(59_999.99, 60_000.01))
        await controller._step()
        assert {side.name for side in controller.router._active} == quoted

    controller.inventory_mgr.inventory = 0.03
    await controller._step()
    assert set(controller.router._active) == {OrderSide.SELL}


def test_one_side_gate_uses_its_configuration() -> None:
    controller = _controller(
        MemoryRepository(), v15={"gate": {"skip_ticks": 5, "one_side_ticks": 2}}
    )
    snapshot = SimpleNamespace(ofi_0p5=0.0, ofi_abs_p95=0.5)
    modes = []
    for drift in (1.0, 3.0, -3.0, 6.0):
        snapshot.mid_drift_ticks_0p2 = drift
        modes.append(controller._directional_gate(snapshot=snapshot)[2])
    assert modes == ["bilateral", "bid_only", "ask_only", "skip"]
