"""Run a paper session against scripted Binance endpoints through the real CLI.

Failure modes covered:
- exchange filters load after the engine and strategy have read the defaults
- a session cannot trade, persist and report without a network or a database
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from analytics import KPIAggregator
from core.config import get_app_config
from tests.offline_market import SYMBOL, MemoryRepository, without_hazard_fit

run_mm_as = importlib.import_module("scripts.run_mm_as")
run_paper_engine = importlib.import_module("scripts.run_paper_engine")


def _message(stream: str, data: dict[str, Any]) -> str:
    return json.dumps({"stream": f"btcusdc@{stream}", "data": data})


class LiveFeed:
    """A quiet market that drops 15 USDC after a second, then ends the session."""

    def __init__(self) -> None:
        self.update_id = 100

    async def __aiter__(self):
        for step in range(30):
            bid = 59_999.9 if step < 20 else 59_984.9
            now = int(time.time() * 1000)
            first, self.update_id = self.update_id + 1, self.update_id + 2
            old = [["59999.90", "0"]] if step == 20 else []
            old_ask = [["60000.00", "0"]] if step == 20 else []
            yield _message(
                "depth@100ms",
                {
                    "e": "depthUpdate",
                    "E": now,
                    "s": SYMBOL,
                    "U": first,
                    "u": self.update_id,
                    "b": [*old, [f"{bid:.2f}", "2.0"]],
                    "a": [*old_ask, [f"{bid + 0.1:.2f}", "2.0"]],
                },
            )
            yield _message(
                "bookTicker",
                {
                    "u": self.update_id,
                    "s": SYMBOL,
                    "b": f"{bid:.2f}",
                    "B": "2.0",
                    "a": f"{bid + 0.1:.2f}",
                    "A": "2.0",
                },
            )
            await asyncio.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(1)

    async def close(self) -> None:
        return None


def _rest(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/v3/exchangeInfo":
        filters = [
            {"filterType": "LOT_SIZE", "stepSize": "0.00100000"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.10000000"},
            {"filterType": "NOTIONAL", "minNotional": "5.00000000"},
        ]
        return httpx.Response(200, json={"symbols": [{"filters": filters}]})
    levels = {"bids": [["59999.90", "2.0"]], "asks": [["60000.00", "2.0"]]}
    return httpx.Response(200, json={"lastUpdateId": 100, **levels})


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch):
    client = httpx.AsyncClient

    def offline_client(**kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("verify", None)
        return client(transport=httpx.MockTransport(_rest), **kwargs)

    async def connect(*_: Any, **__: Any) -> LiveFeed:
        return LiveFeed()

    monkeypatch.setattr(httpx, "AsyncClient", offline_client)
    monkeypatch.setattr("data.binance.ws_stream.connect", connect)
    monkeypatch.setenv("SYMBOLS", SYMBOL)
    without_hazard_fit(monkeypatch)
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()


@pytest.mark.parametrize("fill_mode", ["L2", "L1"])
def test_live_session_quotes_on_exchange_filters_and_reports(
    monkeypatch, tmp_path: Path, fill_mode: str
) -> None:
    repo = MemoryRepository()
    output = tmp_path / "kpi"

    class Aggregator(KPIAggregator):
        async def compute(self, _output_dir: Path) -> Any:
            return await super().compute(output)

    load = run_mm_as.Settings.load

    def load_with_engine(*args: Any, **kwargs: Any) -> Any:
        settings = load(*args, **kwargs)
        engine = {**settings.paper["engine"], "fill_mode": fill_mode}
        settings.paper = {**settings.paper, "engine": engine}
        return settings

    monkeypatch.setattr(run_mm_as.Settings, "load", staticmethod(load_with_engine))
    monkeypatch.setattr(run_mm_as, "KPIAggregator", Aggregator)
    monkeypatch.setattr(run_mm_as, "MarketDataRepository", repo)
    monkeypatch.setattr("simulator.l2_engine.MarketDataRepository", repo)
    # Calibration needs aggregate queries that belong to its own tests.
    monkeypatch.setattr(run_mm_as, "ASAutoCalibrator", _NoCalibration)

    result = CliRunner().invoke(run_mm_as.app, ["--symbol", SYMBOL, "--pnl-interval", "1"])
    assert result.exit_code == 0, result.output
    assert "task error" not in result.output, result.output

    orders = list(repo.orders.values())
    assert orders
    for order in orders:
        # The exchange trades in 0.1 ticks and 0.001 lots, the config in 0.01 and 0.0001.
        assert round(order["px"] * 10, 6).is_integer(), order
        assert round(order["qty"] * 1000, 6).is_integer(), order
    assert repo.fills
    assert {fill["side"] for fill in repo.fills} == {"BUY"}

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["mode"] == "live"
    assert summary["strategy"]["fills_count"] == len(repo.fills)
    assert summary["market"]["resync_count"] == 0
    assert (output / "report.html").exists()


class _NoCalibration:
    def __init__(self, **_: Any) -> None:
        return None

    async def run(self) -> None:
        return None


def test_standalone_paper_engine_uses_exchange_filters(monkeypatch) -> None:
    engines: list[Any] = []

    class Engine(run_paper_engine.L2Engine):  # type: ignore[name-defined,misc]
        def __post_init__(self) -> None:
            super().__post_init__()
            engines.append(self)

    monkeypatch.setattr(run_paper_engine, "L2Engine", Engine)
    monkeypatch.setattr("simulator.l2_engine.MarketDataRepository", MemoryRepository())
    result = CliRunner().invoke(run_paper_engine.app, ["--symbol", SYMBOL, "--attach-stream"])
    assert isinstance(result.exception, (KeyboardInterrupt, SystemExit)) or result.exit_code
    risk = engines[0].risk
    assert (risk.tick_size, risk.lot_size, risk.min_notional) == (0.1, 0.001, 5.0)
    assert engines[0].book.best_bid()[0] == 59_984.9
