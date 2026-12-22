"""One strategy replay must leave exactly one run in storage.

Failure modes:
- the session and its replayer both register, so the newest run has no fills or KPIs
- the session run is never closed
- a standalone replay, which has no session, stops registering its own run
"""

import importlib
from typing import Any, AsyncIterator
from uuid import UUID

import pytest
from typer.testing import CliRunner

from core.config import get_app_config

run_mm_as = importlib.import_module("scripts.run_mm_as")
run_replay = importlib.import_module("scripts.run_replay")


class _RecordingRepo:
    opened: list[UUID]
    closed: list[UUID]

    def __init__(self, settings: Any) -> None:
        _ = settings

    async def register_run(self, *, run_uuid: UUID, **_: Any) -> int:
        self.opened.append(run_uuid)
        return len(self.opened)

    async def complete_run(self, run_uuid: UUID, **_: Any) -> None:
        self.closed.append(run_uuid)

    async def get_last_snapshot_before(self, *_: Any) -> None:
        return None

    async def _no_rows(self, *_: Any, **__: Any) -> AsyncIterator[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in rows:
            yield row

    iter_l2_diffs_from_u = iter_trades = iter_bbo = _no_rows

    async def close(self) -> None:
        return None


class _RecordingKPIs:
    run_ids: list[UUID]

    def __init__(self, *, run_uuid: str, **_: Any) -> None:
        self.run_ids.append(UUID(run_uuid))

    async def compute(self, _output_dir: Any) -> None:
        return None


@pytest.fixture(autouse=True)
def _offline_session(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/unused")
    monkeypatch.setenv("SYMBOLS", "BTCUSDC")
    monkeypatch.setattr(_RecordingRepo, "opened", [], raising=False)
    monkeypatch.setattr(_RecordingRepo, "closed", [], raising=False)
    monkeypatch.setattr(_RecordingKPIs, "run_ids", [], raising=False)
    monkeypatch.setattr(run_mm_as, "MarketDataRepository", _RecordingRepo)
    monkeypatch.setattr(run_mm_as, "KPIAggregator", _RecordingKPIs)
    monkeypatch.setattr(run_replay, "MarketDataRepository", _RecordingRepo)
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()


def test_strategy_replay_stores_only_the_run_that_owns_the_kpis() -> None:
    result = CliRunner().invoke(run_mm_as.app, ["--symbol", "BTCUSDC", "--no-stream"])
    assert result.exit_code == 0, result.output
    assert _RecordingRepo.opened == _RecordingKPIs.run_ids
    assert len(_RecordingRepo.opened) == 1
    assert _RecordingRepo.closed == _RecordingRepo.opened


def test_standalone_replay_registers_and_closes_its_own_run() -> None:
    result = CliRunner().invoke(run_replay.app, ["--symbol", "BTCUSDC", "--quiet"])
    assert result.exit_code == 0, result.output
    assert len(_RecordingRepo.opened) == 1
    assert _RecordingRepo.closed == _RecordingRepo.opened
