"""Replay a recorded market through the real CLI: storage, strategy, engine and KPIs.

Failure modes covered:
- the L2 engine downloads today's order book instead of using the recorded one
- the strategy runs on wall-clock time, so a fast replay places almost no quotes
- orders and fills carry wall-clock timestamps
- KPIs look for market data at wall-clock time, so open inventory is worth nothing
- two replays of the same recording and seed trade differently
- the hash check compares random identifiers, so it can never pass
- a replay that starts mid-session, or meets a gap, loses the book for good
- a recording whose snapshot never connects to its diffs replays without a word
- a quote that the market overtakes before it arrives fills as a taker
- quotes refused by the venue are sent again at every step, or count as cancels
"""

from __future__ import annotations

import csv
import importlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from analytics import KPIAggregator
from core.config import get_app_config
from tests.offline_market import (
    SYMBOL,
    T0,
    MemoryRepository,
    record_market,
    without_hazard_fit,
)

run_mm_as = importlib.import_module("scripts.run_mm_as")
run_replay = importlib.import_module("scripts.run_replay")
check_replay_hash = importlib.import_module("scripts.check_replay_hash")

SECONDS = 60


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch):
    async def no_network(*_: Any, **__: Any) -> None:
        raise AssertionError("a replay must not call the exchange")

    monkeypatch.setattr(httpx.AsyncClient, "get", no_network)
    monkeypatch.setenv("SYMBOLS", SYMBOL)
    monkeypatch.setenv("DETERMINISTIC", "1")
    monkeypatch.setenv("GLOBAL_SEED", "7")
    without_hazard_fit(monkeypatch)
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()


class Replay:
    def __init__(self, repo: MemoryRepository, output: Path) -> None:
        self.repo = repo
        self.summary_path = output / "summary.json"
        self.fills_path = output / "fills.csv"
        self.summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        self.fills = repo.fills

    def tape(self) -> list[tuple[Any, ...]]:
        keys = ("ts", "side", "px", "qty", "liquidity", "fee")
        return [tuple(fill[key] for key in keys) for fill in self.fills]


def replay(
    monkeypatch: pytest.MonkeyPatch, repo: MemoryRepository, output: Path, *args: str
) -> Replay:
    class Aggregator(KPIAggregator):
        async def compute(self, _output_dir: Path) -> Any:
            return await super().compute(output)

    monkeypatch.setattr(run_mm_as, "KPIAggregator", Aggregator)
    monkeypatch.setattr(run_mm_as, "MarketDataRepository", repo)
    monkeypatch.setattr("simulator.l2_engine.MarketDataRepository", repo)
    get_app_config.cache_clear()
    result = CliRunner().invoke(run_mm_as.app, ["--symbol", SYMBOL, "--no-stream", *args])
    assert result.exit_code == 0, result.output
    assert "task error" not in result.output, result.output
    return Replay(repo, output)


def recorded(**kwargs: Any) -> MemoryRepository:
    repo = MemoryRepository()
    record_market(repo, seconds=SECONDS, **kwargs)
    return repo


def test_replay_trades_the_recorded_market_and_reconciles_pnl(monkeypatch, tmp_path) -> None:
    session = replay(monkeypatch, recorded(), tmp_path / "run")
    end = T0 + timedelta(seconds=SECONDS)

    orders = list(session.repo.orders.values())
    assert len(orders) > 20
    assert all(T0 <= order["ts_submit"] <= end for order in orders)
    assert session.fills
    assert all(T0 <= fill["ts"] <= end for fill in session.fills)
    assert [f["ts"] for f in session.fills] == sorted(f["ts"] for f in session.fills)
    assert all(59_990 < fill["px"] < 60_010 for fill in session.fills)
    for fill in session.fills:
        assert fill["liquidity"] == "MAKER"
        assert fill["px"] == session.repo.orders[fill["order_id"]]["px"]
        assert fill["ts"] >= session.repo.orders[fill["order_id"]]["ts_ack"]

    # Recompute PnL from the fills and the last recorded quote.
    signed = [f["qty"] if f["side"] == "BUY" else -f["qty"] for f in session.fills]
    cash = -sum(q * f["px"] for q, f in zip(signed, session.fills))
    fees = sum(0.2 / 10_000 * f["qty"] * f["px"] for f in session.fills)
    last = session.repo.bbo[-1]
    pnl = session.summary["pnl"]
    assert pnl["fees_total"] == pytest.approx(fees)
    assert pnl["pnl_net_mid"] == pytest.approx(
        cash - fees + sum(signed) * (last["bid"] + last["ask"]) / 2
    )
    assert pnl["inventory_max_abs"] <= session.summary["params"]["qmax"]
    assert pnl["inventory_breaches"] == 0

    assert session.summary["market"]["resync_count"] == 0
    assert session.summary["market"]["l2_diffs_count"] == SECONDS * 10
    assert session.summary["meta"]["duration_s"] == pytest.approx(SECONDS, abs=0.2)
    # Placement latency is 12 ms with 5 ms of jitter.
    assert 7 <= session.summary["latency_engine_hazard"]["lat_place_ms_p50"] <= 17


def test_equal_seeds_replay_identically(monkeypatch, tmp_path) -> None:
    first = replay(monkeypatch, recorded(), tmp_path / "first")
    second = replay(monkeypatch, recorded(), tmp_path / "second")
    assert first.fills
    assert first.tape() == second.tape()

    # Pacing the events in real time must not change the outcome.
    monkeypatch.setenv("DETERMINISTIC", "0")
    paced = replay(monkeypatch, recorded(), tmp_path / "paced", "--replay-speed", "300")
    assert paced.tape() == first.tape()

    baseline = tmp_path / "baseline.json"
    options = ["--fills", str(first.fills_path), "--baseline", str(baseline), "--update-baseline"]
    stored = CliRunner().invoke(check_replay_hash.app, [str(first.summary_path), *options])
    assert stored.exit_code == 0, stored.output
    options = ["--fills", str(second.fills_path), "--baseline", str(baseline)]
    checked = CliRunner().invoke(check_replay_hash.app, [str(second.summary_path), *options])
    assert checked.exit_code == 0, checked.output

    # The check must still notice a changed trade.
    with second.fills_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["px"] = str(float(rows[0]["px"]) + 0.01)
    with second.fills_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    changed = CliRunner().invoke(check_replay_hash.app, [str(second.summary_path), *options])
    assert changed.exit_code == 1


def test_replay_can_start_after_the_snapshot(monkeypatch, tmp_path) -> None:
    start = T0 + timedelta(seconds=30)
    session = replay(monkeypatch, recorded(), tmp_path / "late", "--from-ts", start.isoformat())
    assert session.fills
    assert min(order["ts_submit"] for order in session.repo.orders.values()) >= start
    assert session.summary["market"]["resync_count"] == 0


def test_replay_recovers_from_a_recorded_gap(monkeypatch, tmp_path) -> None:
    """The feed drops for 10 s. The new snapshot lands just after the first new diffs."""

    repo = MemoryRepository()
    last_id = record_market(repo, seconds=20)
    resumed = T0 + timedelta(seconds=30)
    record_market(repo, start=resumed, seconds=30, first_update_id=last_id + 500, snapshot=False)
    state = MemoryRepository()
    record_market(state, start=resumed, seconds=1, first_update_id=last_id + 500)
    repo.snapshots.append(
        {**state.snapshots[0], "ts_snapshot": resumed + timedelta(milliseconds=350)}
    )
    session = replay(monkeypatch, repo, tmp_path / "gap")
    assert session.summary["market"]["resync_count"] == 1
    assert any(fill["ts"] < T0 + timedelta(seconds=20) for fill in session.fills)
    assert any(fill["ts"] > resumed + timedelta(seconds=1) for fill in session.fills)


def test_recording_without_a_usable_snapshot_is_reported(monkeypatch, tmp_path, caplog) -> None:
    """Older recordings took the snapshot before the socket opened and lost the first diffs."""

    repo = MemoryRepository()
    record_market(repo, seconds=5)
    repo.snapshots[0]["last_update_id"] -= 400
    session = replay(monkeypatch, repo, tmp_path / "old")
    assert not session.fills
    assert "out of sync for 50 of 50 diffs" in caplog.text
    assert session.summary["quality"]["status"] == "WARN"


def test_quotes_never_take_liquidity_in_a_moving_market(monkeypatch, tmp_path) -> None:
    """Best quotes arrive after the book has moved, as in a live feed.

    After each drop the strategy still sees the old price and sends a buy above the ask.
    """

    repo = recorded()
    for row in repo.bbo:
        row["ts"] += timedelta(milliseconds=300)
    session = replay(monkeypatch, repo, tmp_path / "moving")
    assert session.fills
    assert {fill["liquidity"] for fill in session.fills} == {"MAKER"}

    orders = sorted(session.repo.orders.values(), key=lambda order: order["ts_submit"])
    refused = [order for order in orders if order["status"] == "REJECTED"]
    # The market jumps every 2.5 s. Each jump can surprise one quote, once.
    assert 0 < len(refused) <= SECONDS / 2.5
    # A refused side waits for the replacement cooldown instead of insisting.
    for order in refused:
        same_side = [
            o["ts_submit"]
            for o in orders
            if o["side"] == order["side"] and o["ts_submit"] > order["ts_done"]
        ]
        assert not same_side or same_side[0] - order["ts_done"] >= timedelta(milliseconds=500)
    assert max(order["ts_submit"] for order in orders) > T0 + timedelta(seconds=SECONDS - 5)

    strategy = session.summary["strategy"]
    assert strategy["orders_rejected"] == len(refused)
    assert strategy["orders_submitted"] == len(orders)
    assert strategy["orders_canceled"] == sum(order["status"] == "CANCELED" for order in orders)
    # A refused order was never exposed to the market.
    assert len(session.repo.exposures) == len(orders) - len(refused)


def test_standalone_replay_uses_the_requested_symbol(monkeypatch) -> None:
    asked: list[str] = []

    class Repo(MemoryRepository):
        async def get_last_snapshot_before(self, symbol: str, ts: datetime | None) -> None:
            asked.append(symbol)

    monkeypatch.setenv("SYMBOLS", "ETHUSDC")
    get_app_config.cache_clear()
    monkeypatch.setattr(run_replay, "MarketDataRepository", Repo())
    result = CliRunner().invoke(run_replay.app, ["--symbol", SYMBOL, "--quiet"])
    assert result.exit_code == 0, result.output
    assert set(asked) == {SYMBOL}
