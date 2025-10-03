"""Launch the paper trading engine in isolation."""
from __future__ import annotations

import asyncio

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / 'src'
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import typer

from core.config import Settings
from core.eventbus import EventBus
from data.binance.ws_stream import BinanceWebSocketStream
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules

app = typer.Typer(help="Run the paper engine with either L1 or L2 matching.")


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol, e.g. BTCUSDC"),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    depth: str = typer.Option("auto", help="Engine type: auto, l1 or l2"),
    attach_stream: bool = typer.Option(
        False,
        "--attach-stream/--no-attach-stream",
        help="Attach a Binance WebSocket stream in the same process (for quick tests).",
    ),
) -> None:
    """Boot a standalone paper engine consumption loop."""

    async def _run() -> None:
        settings = Settings.load(venue, symbol=symbol)
        bus: EventBus = EventBus()
        rules = PaperRules.from_settings(settings, symbol=symbol)
        engine_choice = depth.lower()
        if engine_choice == "auto":
            engine_choice = rules.fill_mode.lower()
        engine_cls = L2Engine if engine_choice == "l2" else L1Engine
        engine = engine_cls(settings=settings, bus=bus, rules=rules, symbol=symbol)

        tasks = [asyncio.create_task(engine.run(), name="paper_engine")]

        stream: BinanceWebSocketStream | None = None
        if attach_stream:
            stream = BinanceWebSocketStream(settings=settings, symbols=[symbol], bus=bus)
            tasks.append(asyncio.create_task(stream.run(), name="binance_stream"))

        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            if stream is not None:
                await stream.stop()

    asyncio.run(_run())


if __name__ == "__main__":
    app()