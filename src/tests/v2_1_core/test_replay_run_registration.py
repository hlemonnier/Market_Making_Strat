"""One strategy replay must leave exactly one run in storage.

Failure modes:
- the session and its replayer both register, so the newest run has no fills or KPIs
- the session run is never closed
- a standalone replay, which has no session, stops registering its own run
"""

import importlib
from typing import Any
from uuid import UUID

import pytest
from typer.testing import CliRunner

from tests.offline_market import SYMBOL, MemoryRepository, without_hazard_fit

run_mm_as = importlib.import_module("scripts.run_mm_as")
run_replay = importlib.import_module("scripts.run_replay")


class _RecordingKPIs:
    run_ids: list[UUID]

    def __init__(self, *, run_uuid: str, **_: Any) -> None:
        self.run_ids.append(UUID(run_uuid))

    async def compute(self, _output_dir: Any) -> list[str]:
        return []


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> MemoryRepository:
    repo = MemoryRepository()
    monkeypatch.setenv("SYMBOLS", SYMBOL)
    monkeypatch.setattr(_RecordingKPIs, "run_ids", [], raising=False)
    monkeypatch.setattr(run_mm_as, "MarketDataRepository", repo)
    monkeypatch.setattr(run_mm_as, "KPIAggregator", _RecordingKPIs)
    monkeypatch.setattr(run_replay, "MarketDataRepository", repo)
    without_hazard_fit(monkeypatch)
    return repo


def test_strategy_replay_stores_only_the_run_that_owns_the_kpis(repo) -> None:
    result = CliRunner().invoke(run_mm_as.app, ["--symbol", SYMBOL, "--no-stream"])
    assert result.exit_code == 0, result.output
    assert "task error" not in result.output, result.output
    assert list(repo.runs) == _RecordingKPIs.run_ids
    [run] = repo.runs.values()
    assert run["ended_at"] >= run["started_at"]


def test_standalone_replay_registers_and_closes_its_own_run(repo) -> None:
    result = CliRunner().invoke(run_replay.app, ["--symbol", SYMBOL, "--quiet"])
    assert result.exit_code == 0, result.output
    [run] = repo.runs.values()
    assert run["ended_at"] >= run["started_at"]
