"""A fitted hazard model must describe the data, or never reach the engine.

Failure modes covered:
- steps without depletion drive the predicted rates to zero
- coefficients of a daily cycle are fitted on a few minutes and extrapolate wildly
- predicted times are not capped like the observed ones, which hides the real error
- a fit that is worse than the configured coefficients is stored, and the engine loads it
- the engine loads a stored fit that was never validated
"""

from __future__ import annotations

import asyncio
import importlib
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest
import typer

from calibration.dataset_builder import HazardDataset, HazardDatasetBuilder
from calibration.hazard_eval import HazardEvaluator
from calibration.hazard_fit import HazardFitResult, HazardFitter
from core.config import Settings
from simulator.l2_engine import L2Engine
from tests.offline_market import (
    SYMBOL,
    T0,
    VENUE,
    FakeBinanceRest,
    MemoryRepository,
    engine_session,
    record_queue_market,
    rest_snapshot,
)

run_hazard_offline = importlib.import_module("scripts.run_hazard_offline")
BUSY_AT_THE_FRONT = (0.3, 0.15, 0.08, 0.04)


def _dataset(repo: MemoryRepository, start: datetime, seconds: float) -> HazardDataset:
    builder = HazardDatasetBuilder(
        settings=Settings.load(VENUE, symbol=SYMBOL),
        repo=repo,  # type: ignore[arg-type]
        dt_ms=200,
        deltas=[0, 1, 2, 3],
        size_profiles={"small": 0.2},
    )
    end = start + timedelta(seconds=seconds)
    return asyncio.run(builder.build(SYMBOL, start=start, end=end))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def test_predicted_rates_match_bursty_depletion() -> None:
    repo = MemoryRepository()
    record_queue_market(repo, activity=BUSY_AT_THE_FRONT, seconds=240)
    dataset = _dataset(repo, T0, 235)
    idle = _mean([float(s.delta_qty_total == 0) for s in dataset.samples])
    assert idle > 0.5

    fit = HazardFitter(rho_min=1e-6, rho_max=1e3).fit(dataset)
    evaluator = HazardEvaluator(fit)
    for delta in (0, 1, 2, 3):
        group = [s for s in dataset.samples if s.delta_ticks == delta]
        observed = _mean([s.delta_qty_total / s.window_s for s in group])
        predicted = _mean([evaluator._predict_rates(s)["total"] for s in group])
        assert predicted == pytest.approx(observed, rel=0.25), delta
    # Only the front of the queue trades in this market.
    shares = {
        delta: _mean(
            [
                evaluator._predict_rates(s)["mo"] / evaluator._predict_rates(s)["total"]
                for s in dataset.samples
                if s.delta_ticks == delta
            ]
        )
        for delta in (0, 3)
    }
    assert shares[0] > 0.5 > shares[3]


def test_daily_cycle_needs_a_full_day() -> None:
    repo = MemoryRepository()
    record_queue_market(repo, activity=BUSY_AT_THE_FRONT, seconds=60)
    dataset = _dataset(repo, T0, 55)
    fitter = HazardFitter(rho_min=1e-6, rho_max=1e3)

    def cycle(fit: HazardFitResult) -> list[float]:
        names = fit.feature_names
        return [abs(fit.beta_total[names.index(name)]) for name in ("tod_sin", "tod_cos")]

    assert cycle(fitter.fit(dataset)) == [0.0, 0.0]

    busy = [
        replace(s, ts=s.ts + timedelta(hours=12), tod_sin=-s.tod_sin, tod_cos=-s.tod_cos)
        for s in dataset.samples
    ]
    quiet = [replace(s, delta_qty_total=s.delta_qty_total / 4) for s in dataset.samples]
    later = [replace(s, ts=s.ts + timedelta(hours=24)) for s in quiet]
    day = replace(dataset, samples=[*quiet, *busy, *later])
    assert max(cycle(fitter.fit(day))) > 0.1


def test_reported_time_error_is_capped_on_both_sides() -> None:
    repo = MemoryRepository()
    record_queue_market(repo, activity=BUSY_AT_THE_FRONT, seconds=60)
    dataset = _dataset(repo, T0, 55)
    never = HazardFitResult(
        feature_names=("bias",),
        beta_total=(-50.0,),
        beta_ratio=(0.0,),
        dt_ms=200,
        rho_min=1e-9,
        rho_max=1e3,
        metadata={},
    )
    assert HazardEvaluator(never).evaluate(dataset).ttf_mae_ms <= 10_000


class _Persistence:
    def __init__(self) -> None:
        self.fits: list[HazardFitResult] = []

    async def insert_fit(self, *, fit: HazardFitResult, **_: Any) -> int:
        self.fits.append(fit)
        return len(self.fits)


def _calibrate(repo: MemoryRepository, seconds: float) -> _Persistence:
    persistence = _Persistence()
    asyncio.run(
        run_hazard_offline.run_pipeline(
            settings=Settings.load(VENUE, symbol=SYMBOL),
            repo=repo,
            persistence=persistence,
            symbol=SYMBOL,
            start=T0,
            end=T0 + timedelta(seconds=seconds),
            dt_ms=200,
            deltas=(0, 1, 2, 3),
            size_profiles={"small": 0.2},
            mode="fit",
        )
    )
    return persistence


def test_only_a_fit_that_wins_out_of_sample_is_stored(capsys) -> None:
    steady = MemoryRepository()
    record_queue_market(steady, activity=BUSY_AT_THE_FRONT, seconds=240)
    stored = _calibrate(steady, 235).fits
    assert len(stored) == 1 and stored[0].validated
    assert "configured" in capsys.readouterr().out

    # The last part of the window behaves in the opposite way to the part used to fit.
    changed = MemoryRepository()
    last_id = record_queue_market(changed, activity=(0.6, 0.3, 0.0, 0.0), seconds=160)
    record_queue_market(
        changed,
        activity=(0.0, 0.0, 0.3, 0.6),
        start=T0 + timedelta(seconds=160),
        seconds=80,
        first_update_id=last_id,
        seed=2,
    )
    persistence = _Persistence()
    with pytest.raises(typer.Exit) as refused:
        persistence = _calibrate(changed, 235)
    assert refused.value.exit_code == 1
    assert persistence.fits == []
    assert "not stored" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("validated", [True, False])
async def test_engine_only_uses_validated_fits(monkeypatch, caplog, validated: bool) -> None:
    fit = HazardFitResult(
        feature_names=("bias",),
        beta_total=(0.0,),
        beta_ratio=(0.0,),
        dt_ms=200,
        rho_min=1e-6,
        rho_max=1e3,
        metadata={"validated": 1.0} if validated else {"sample_count": 10.0},
    )

    async def latest(self: Any, symbol: str) -> HazardFitResult:
        return fit

    monkeypatch.setattr("data.storage.repo_hazard.HazardPersistence.latest_fit", latest)
    monkeypatch.setattr("simulator.l2_engine.MarketDataRepository", MemoryRepository())
    rest = FakeBinanceRest([rest_snapshot(10, bids=[(99.9, 4.0)], asks=[(100.1, 1.0)])])
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)
    async with engine_session(L2Engine, queue_model="hazard") as session:
        assert isinstance(session.engine, L2Engine)
        model = session.engine._queue_model
        assert model is not None
        assert (model.coeffs is None) is validated
        assert ("not validated" in caplog.text) is not validated
