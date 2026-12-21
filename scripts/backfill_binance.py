"""Command line interface for historical backfill from Binance REST endpoints."""

from __future__ import annotations

import asyncio
from datetime import datetime

import typer

from core.config import Settings
from data.binance.rest import BinanceRestClient
from data.storage.repo import MarketDataRepository

app = typer.Typer(help="Backfill historical market data from Binance REST APIs.")


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol, e.g. BTCUSDC"),
    venue: str = typer.Option("binance_spot", help="Venue name as defined in configs"),
    start: datetime = typer.Option(None, help="Start datetime ISO8601"),
    end: datetime = typer.Option(None, help="End datetime ISO8601"),
) -> None:
    """Entrypoint that schedules an asynchronous backfill."""

    async def _run() -> None:
        settings = Settings.load(venue)
        repo = MarketDataRepository.from_settings(settings)
        client = BinanceRestClient(settings=settings, symbol=symbol)
        await repo.ensure_schema()
        await client.backfill(repo=repo, symbol=symbol, start=start, end=end)

    asyncio.run(_run())


if __name__ == "__main__":
    app()
