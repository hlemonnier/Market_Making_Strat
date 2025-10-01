"""Wire the Avellaneda–Stoikov strategy to the paper engine."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


import typer

from accounting.reporting import SessionAccounting
from core.config import AppConfig, Settings, get_app_config
from core.eventbus import EventBus
from core.types import MarketDataEvent
from data.binance.ws_stream import BinanceWebSocketStream
from data.storage.repo import MarketDataRepository
from data.storage.sinks import TradingSink
from replay.replayer import MarketDataReplayer
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules
from strategy.as_v1.controller import AvellanedaStoikovV1, load_strategy_config

app = typer.Typer(help="Run the AS strategy loop with the paper engine.")


def _parse_iso8601(value: str | None) -> Optional[datetime]:
    if value in (None, ""):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:  # pragma: no cover - CLI validation guard
        raise typer.BadParameter(f"Invalid ISO timestamp: {value}") from exc


@app.command()
def main(
    symbol: str | None = typer.Option(
        None,
        "--symbol",
        help="Trading symbol (defaults to primary symbol from configuration)",
    ),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    pnl_interval: int = typer.Option(10, help="Seconds between PnL prints"),
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Attach live Binance websocket (disable when replaying from storage).",
    ),
    from_ts: str | None = typer.Option(
        None,
        "--from-ts",
        help="ISO start timestamp for replay mode (requires --no-stream).",
    ),
    to_ts: str | None = typer.Option(
        None,
        "--to-ts",
        help="ISO end timestamp for replay mode (requires --no-stream).",
    ),
    replay_speed: float = typer.Option(
        1.0,
        "--replay-speed",
        help="Speed factor for replay mode (ignored when streaming).",
    ),
) -> None:
    """Run the strategy, ingest source, and paper engine concurrently."""

    async def _run() -> None:
        app_cfg = get_app_config()
        effective_symbol = symbol or app_cfg.primary_symbol
        settings = Settings.load(venue, symbol=effective_symbol)
        bus: EventBus[MarketDataEvent] = EventBus()
        rules = PaperRules.from_settings(settings, symbol=effective_symbol)
        repo = MarketDataRepository(settings=settings)
        TradingSink(repo=repo, bus=bus)

        strategy_config_path = ROOT / "configs" / "strategy" / "as.yml"
        strat_cfg = load_strategy_config(strategy_config_path)
        if "refresh_ms" not in strat_cfg:
            strat_cfg["refresh_ms"] = 100

        ws_stream: BinanceWebSocketStream | None = None
        replayer: MarketDataReplayer | None = None
        replay_task: asyncio.Task[None] | None = None

        if stream:
            ws_stream = BinanceWebSocketStream(settings=settings, symbols=[effective_symbol], bus=bus, repo=repo)
        else:
            from_dt = _parse_iso8601(from_ts)
            to_dt = _parse_iso8601(to_ts)
            update_data: dict[str, object] = {"symbols": [effective_symbol], "replay_speed": replay_speed}
            if from_dt is not None:
                update_data["replay_from"] = from_dt
            if to_dt is not None:
                update_data["replay_to"] = to_dt
            app_cfg: AppConfig = settings.app.model_copy(update=update_data)
            replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus, config=app_cfg)

        engine_cls = L2Engine if rules.fill_mode.upper() == "L2" else L1Engine
        engine = engine_cls(settings=settings, bus=bus, rules=rules, symbol=effective_symbol)
        controller = AvellanedaStoikovV1(
            settings=settings,
            rules=rules,
            bus=bus,
            repo=repo,
            config=strat_cfg,
        )
        accounting = SessionAccounting(mark_mode=rules.mark_mode)
        bus.subscribe("market_data", accounting.on_market_data)
        bus.subscribe("fills", accounting.on_fill)

        async def _pnl_printer() -> None:
            while True:
                await asyncio.sleep(pnl_interval)
                report = accounting.snapshot()
                typer.echo(
                    f"PnL={report.total_pnl:.2f} cash={report.cash:.2f} position={report.position:.4f} fees={report.fees_paid:.2f}"
                )

        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(engine.run(), name="paper_engine"),
            asyncio.create_task(controller.run(), name="strategy"),
            asyncio.create_task(_pnl_printer(), name="pnl_printer"),
        ]

        if ws_stream is not None:
            tasks.append(asyncio.create_task(ws_stream.run(), name="binance_stream"))
        elif replayer is not None:
            replay_task = asyncio.create_task(replayer.run(), name="replay")

        try:
            if replay_task is not None:
                await replay_task
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            else:
                await asyncio.gather(*tasks)
        except asyncio.CancelledError:  # pragma: no cover - graceful shutdown
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if ws_stream is not None:
                await ws_stream.stop()
            await repo.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        typer.echo("Run interrupted by user.")


if __name__ == "__main__":
    app()
