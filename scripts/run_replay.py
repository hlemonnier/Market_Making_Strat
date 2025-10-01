"""Replay stored market data back into the event bus."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import typer

from core.config import Settings
from core.eventbus import EventBus
from core.types import MarketDataEvent
from data.storage.repo import MarketDataRepository
from replay.replayer import MarketDataReplayer

app = typer.Typer(help="Replay historical market data into the simulator stack.")


async def _noop_consumer(event: MarketDataEvent) -> None:  # pragma: no cover - CLI helper
    _ = event


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol, e.g. BTCUSDT"),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress market_data console output"),
) -> None:
    """Fire up the asynchronous replayer."""

    async def _run() -> None:
        settings = Settings.load(venue, symbol=symbol)
        bus = EventBus[MarketDataEvent]()
        repo = MarketDataRepository(settings=settings)
        if not quiet:
            bus.subscribe("market_data", _noop_consumer)
        replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus)
        try:
            await replayer.run()
        finally:
            await repo.close()

    asyncio.run(_run())


if __name__ == "__main__":
    app()
