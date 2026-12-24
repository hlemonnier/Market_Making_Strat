"""The calibration command must fit, store and evaluate a model from recorded data.

Failure modes covered:
- the command reports connection errors after storing its result, as if it had failed
- a stored model cannot be loaded for the evaluation, or by the L2 engine
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from datetime import timedelta

import pytest
from typer.testing import CliRunner

from core.config import Settings
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository, record_market
from tests.postgres.conftest import Database
from tests.postgres.test_replay_from_storage import _store

run_hazard_offline = importlib.import_module("scripts.run_hazard_offline")
pytestmark = pytest.mark.postgres


def test_fit_then_evaluate_from_the_command_line(
    database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    recording = MemoryRepository()
    record_market(recording, seconds=20)
    _store(recording)

    def run(mode: str) -> str:
        window = ["--from", T0.isoformat(), "--to", (T0 + timedelta(seconds=15)).isoformat()]
        arguments = ["--symbol", SYMBOL, "--mode", mode, "--dt-ms", "500", *window]
        result = CliRunner().invoke(run_hazard_offline.app, arguments)
        assert result.exit_code == 0, (result.output, result.exception)
        return result.output

    assert "Stored hazard fit #1" in run("fit")
    assert "TTF MAE" in run("report")
    assert "Stored hazard evaluation #1" in run("eval")

    async def load() -> int:
        repo = MarketDataRepository(settings=Settings.load(VENUE, symbol=SYMBOL))
        try:
            fit = await HazardPersistence(repo.engine).latest_fit(SYMBOL)
            assert fit is not None
            return fit.dt_ms
        finally:
            await repo.close()

    assert asyncio.run(load()) == 500
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
