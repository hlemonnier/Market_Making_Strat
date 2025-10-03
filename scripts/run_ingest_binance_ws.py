"""Real-time ingestion loop for Binance WebSocket feeds."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import typer

from core.config import Settings
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent
from data.binance.ws_stream import BinanceWebSocketStream
from data.storage.repo import MarketDataRepository

app = typer.Typer(help="Stream Binance websockets, persist into Postgres, and print BBO updates.")


async def _print_bbo(message: dict[str, Any]) -> None:
    typer.echo(
        f"[{message['symbol']}] bid={message['bid']} ({message['bid_sz']}) | "
        f"ask={message['ask']} ({message['ask_sz']})"
    )


async def _debug_market_event(event: MarketDataEvent) -> None:
    typer.echo(f"[market_data] {event.type.value} {event.payload}")


@app.command()
def main(
    symbols: list[str] = typer.Option(
        ["BTCUSDC"],
        "--symbols",
        "-s",
        help="Trading symbol(s), e.g. BTCUSDC",
        show_default=False,
    ),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    verbose: bool = typer.Option(
        False,
        "--verbose/--quiet",
        help="Enable verbose logging (websocket URL, reconnects)",
    ),
) -> None:
    """Start the stream until cancelled."""

    symbol_list = [symbol.upper() for symbol in (symbols or ["BTCUSDC"])]

    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    typer.echo("Starting Binance stream for: {}".format(", ".join(symbol_list)))

    async def _run() -> None:
        settings = Settings.load(venue, symbol=symbol_list[0])
        bus: EventBus[MarketDataEvent] = EventBus()
        repo = MarketDataRepository(settings=settings)
        try:
            for sym in symbol_list:
                bus.subscribe(f"md.bbo.{sym}", _print_bbo)
            if verbose:
                bus.subscribe("market_data", _debug_market_event)
            stream = BinanceWebSocketStream(
                settings=settings,
                symbols=symbol_list,
                bus=bus,
                repo=repo,
            )
            await stream.run()
        finally:
            await repo.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        typer.echo("Ingestion stopped by user.")


if __name__ == "__main__":
    app()
