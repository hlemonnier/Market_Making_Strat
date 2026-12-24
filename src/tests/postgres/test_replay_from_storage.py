"""A replay must trade the same from Postgres as from the in-memory test repository.

Failure modes covered:
- the in-memory repository that the offline tests rely on hides a difference in the SQL
- decimals, JSON ladders or timestamps change on their way through the database
- the session cannot store its run, orders and fills, or compute KPIs from them
- the CLI cannot find the stored run
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from core.config import Settings, get_app_config
from data.storage.repo import MarketDataRepository
from tests.e2e import test_replay_session as offline
from tests.offline_market import (
    SYMBOL,
    VENUE,
    MemoryRepository,
    record_market,
    without_hazard_fit,
)
from tests.postgres.conftest import Database

mm_cli = importlib.import_module("scripts.mm_cli")
pytestmark = pytest.mark.postgres


def _store(recording: MemoryRepository) -> None:
    async def copy() -> None:
        repo = MarketDataRepository(settings=Settings.load(VENUE, symbol=SYMBOL))
        try:
            for snapshot in recording.snapshots:
                await repo.insert_snapshot({**snapshot, "ts": snapshot["ts_snapshot"]})
            await repo.insert_l2_diff_batch(recording.diffs)
            await repo.insert_bbo_batch(recording.bbo)
            await repo.insert_trades_batch(recording.trades)
        finally:
            await repo.close()

    asyncio.run(copy())


def test_replay_from_postgres_matches_the_offline_replay(
    database: Database, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SYMBOLS", SYMBOL)
    monkeypatch.setenv("DETERMINISTIC", "1")
    monkeypatch.setenv("GLOBAL_SEED", "7")
    recording = MemoryRepository()
    record_market(recording, seconds=30)
    _store(recording)

    # Nothing is replaced here except the output directory.
    class Aggregator(offline.KPIAggregator):
        async def compute(self, _output_dir: Path):
            return await super().compute(tmp_path / "stored")

    with monkeypatch.context() as patch:
        patch.setattr(offline.run_mm_as, "KPIAggregator", Aggregator)
        get_app_config.cache_clear()
        result = CliRunner().invoke(offline.run_mm_as.app, ["--symbol", SYMBOL, "--no-stream"])
    assert result.exit_code == 0, result.output
    assert "task error" not in result.output, result.output

    without_hazard_fit(monkeypatch)
    expected = offline.replay(monkeypatch, recording, tmp_path / "offline")
    stored = database.query("""
        SELECT f.ts, o.side::text AS side, f.px, f.qty, f.liquidity::text AS liquidity, f.fee
        FROM mm.fills f JOIN mm.orders o ON o.id = f.order_id ORDER BY f.id
        """)
    assert expected.fills
    assert len(stored) == len(expected.fills)
    for row, fill in zip(stored, expected.fills):
        assert (row["ts"], row["side"], row["liquidity"]) == (
            fill["ts"],
            fill["side"],
            fill["liquidity"],
        )
        assert (float(row["px"]), float(row["qty"])) == (fill["px"], fill["qty"])
        assert float(row["fee"]) == pytest.approx(fill["fee"], abs=1e-10)

    summary = offline.json.loads((tmp_path / "stored" / "summary.json").read_text("utf-8"))
    assert summary["pnl"] == pytest.approx(expected.summary["pnl"], abs=1e-6)
    assert summary["market"] == pytest.approx(expected.summary["market"])
    assert database.query("SELECT count(*) AS n FROM mm.runs") == [{"n": 1}]
    run = asyncio.run(mm_cli._fetch_latest_run(SYMBOL, "replay"))
    assert run is not None and run["ended_at"] >= run["started_at"]
    assert asyncio.run(mm_cli._fetch_symbols_with_runs(mode_filter="replay")) == [SYMBOL]
