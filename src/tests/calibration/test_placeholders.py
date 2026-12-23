"""Code that is not implemented must say so instead of reporting success.

Failure modes covered:
- placeholder calibrators return normally, or store config values as calibrated
- the backfill command crashes on missing repository methods, or does nothing
"""

from __future__ import annotations

import importlib

import pytest
from typer.testing import CliRunner

from calibration.gamma_auto import GammaAutoCalibrator
from calibration.glm_poisson import PoissonIntensityCalibrator
from calibration.spread_pi import SpreadPIController
from core.config import Settings
from tests.offline_market import SYMBOL, VENUE, MemoryRepository


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placeholder", [GammaAutoCalibrator, PoissonIntensityCalibrator, SpreadPIController]
)
async def test_placeholder_calibrators_refuse_to_run(monkeypatch, placeholder) -> None:
    repo = MemoryRepository()
    monkeypatch.setattr("calibration.gamma_auto.MarketDataRepository", repo, raising=False)
    with pytest.raises(NotImplementedError):
        await placeholder(settings=Settings.load(VENUE, symbol=SYMBOL), symbol=SYMBOL).run()
    assert repo.params == []


def test_backfill_command_reports_that_it_is_not_implemented() -> None:
    backfill = importlib.import_module("scripts.backfill_binance")
    result = CliRunner().invoke(backfill.app, ["--symbol", SYMBOL])
    assert result.exit_code == 1
    assert "not implemented" in result.output
