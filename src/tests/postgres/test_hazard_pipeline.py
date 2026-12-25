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
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository, record_queue_market
from tests.postgres.conftest import Database
from tests.postgres.test_replay_from_storage import _store

run_hazard_offline = importlib.import_module("scripts.run_hazard_offline")
pytestmark = pytest.mark.postgres


def test_fit_then_evaluate_from_the_command_line(
    database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    recording = MemoryRepository()
    record_queue_market(recording, activity=(0.3, 0.15, 0.08, 0.04), seconds=240)
    _store(recording)

    def run(mode: str) -> str:
        start = T0.isoformat().replace("+00:00", "Z")
        window = ["--from", start, "--to", (T0 + timedelta(seconds=235)).isoformat()]
        arguments = ["--symbol", SYMBOL, "--mode", mode, "--dt-ms", "200", *window]
        arguments += ["--size-set", "small", "--deltas", "0,1,2,3"]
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
            assert fit is not None and fit.validated
            return fit.dt_ms
        finally:
            await repo.close()

    assert asyncio.run(load()) == 200
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
