from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Iterable, Mapping

import pytest
from typer.testing import CliRunner

from calibration.dataset_builder import HazardDatasetBuilder
from calibration.hazard_eval import HazardEvaluator
from calibration.hazard_fit import HazardFitter
from core.config import Settings, get_app_config
from core.types import OrderSide
from scripts import run_hazard_offline


class _FakeRepo:
    def __init__(
        self,
        snapshot: Mapping[str, Any],
        diffs: Iterable[Mapping[str, Any]],
        trades: Iterable[Mapping[str, Any]],
    ):
        self._snapshot = snapshot
        self._diffs = list(diffs)
        self._trades = list(trades)

    async def get_last_snapshot_before(
        self, symbol: str, ts: datetime | None
    ) -> Mapping[str, Any] | None:
        return self._snapshot

    async def iter_l2_diffs_from_u(
        self,
        symbol: str,
        u_min: int,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        for row in self._diffs:
            yield row

    async def iter_trades(
        self,
        symbol: str,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        for row in self._trades:
            yield row


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://mm_user:change_me@localhost:5432/mm_sim")
    monkeypatch.setenv("SYMBOLS", "BTCUSDC")
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()


def _build_synthetic_repo(start: datetime) -> _FakeRepo:
    snapshot = {
        "ts_snapshot": start,
        "symbol": "BTCUSDC",
        "last_update_id": 500,
        "bids": [["100.0", "1.0"], ["99.9", "2.0"]],
        "asks": [["100.1", "1.5"], ["100.2", "3.0"]],
    }
    diff1 = {
        "ts": start + timedelta(milliseconds=500),
        "symbol": "BTCUSDC",
        "u_from": 501,
        "u_to": 502,
        "bids": [["100.0", "0.4"]],
        "asks": [["100.1", "1.6"]],
    }
    diff2 = {
        "ts": start + timedelta(seconds=1),
        "symbol": "BTCUSDC",
        "u_from": 503,
        "u_to": 504,
        "bids": [["100.0", "0.2"]],
        "asks": [["100.1", "1.8"]],
    }
    trade1 = {
        "ts": start + timedelta(milliseconds=500),
        "symbol": "BTCUSDC",
        "px": "100.0",
        "sz": "0.5",
        "aggressor": "S",
        "trade_id": 1,
    }
    trade2 = {
        "ts": start + timedelta(seconds=1),
        "symbol": "BTCUSDC",
        "px": "100.0",
        "sz": "0.3",
        "aggressor": "S",
        "trade_id": 2,
    }
    return _FakeRepo(snapshot, [diff1, diff2], [trade1, trade2])


@pytest.mark.asyncio
async def test_dataset_builder_creates_samples(monkeypatch):
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    repo = _build_synthetic_repo(start)
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    builder = HazardDatasetBuilder(
        settings=settings,
        repo=repo,  # type: ignore[arg-type]
        dt_ms=500,
        deltas=[0, 1],
        size_profiles={"small": 0.2},
        horizons=(1.0, 2.0),
    )
    dataset = await builder.build("BTCUSDC", start=start, end=start + timedelta(seconds=2))
    assert len(dataset.samples) > 0
    sample = dataset.samples[0]
    assert sample.side is OrderSide.BUY
    assert sample.delta_qty_total > 0
    assert sample.delta_qty_aggr > 0
    assert sample.ttf == math.inf or sample.ttf >= 0
    assert sample.fill_ratios[1.0] >= 0


@pytest.mark.asyncio
async def test_hazard_fit_and_eval_deterministic():
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    repo = _build_synthetic_repo(start)
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    builder = HazardDatasetBuilder(
        settings=settings,
        repo=repo,  # type: ignore[arg-type]
        dt_ms=500,
        deltas=[0, 1],
        size_profiles={"small": 0.2},
        horizons=(1.0, 2.0),
    )

    dataset = await builder.build("BTCUSDC", start=start, end=start + timedelta(seconds=2))

    fitter = HazardFitter(rho_min=1e-6, rho_max=1000.0)
    fit1 = fitter.fit(dataset)
    fit2 = fitter.fit(dataset)
    assert fit1.beta_total == pytest.approx(fit2.beta_total)

    evaluator = HazardEvaluator(fit1)
    report = evaluator.evaluate(dataset)
    assert report.ttf_mae_ms >= 0
    assert report.fill_ratio_mae[1.0] >= 0


def test_cli_invokes_pipeline(monkeypatch):
    called = {}

    async def fake_run_pipeline(**kwargs):
        called.update(kwargs)

    class DummyEngine:
        async def dispose(self):
            return None

    class DummyRepo:
        def __init__(self, settings):
            self.engine = DummyEngine()

    monkeypatch.setattr(run_hazard_offline, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(
        run_hazard_offline, "MarketDataRepository", lambda settings: DummyRepo(settings)
    )

    runner = CliRunner()
    result = runner.invoke(
        run_hazard_offline.app,
        [
            "--symbol",
            "BTCUSDC",
            "--mode",
            "fit",
            "--from",
            "2025-01-01T00:00:00Z",
            "--to",
            "2025-01-01T00:00:02Z",
            "--deltas",
            "0,1",
        ],
    )
    assert result.exit_code == 0
    assert called["mode"] == "fit"
    assert called["symbol"] == "BTCUSDC"
