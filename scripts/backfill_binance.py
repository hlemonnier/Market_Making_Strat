"""Command line interface for historical backfill from Binance REST endpoints."""

from __future__ import annotations

import typer

app = typer.Typer(help="Backfill historical market data from Binance REST APIs (not implemented).")


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol, e.g. BTCUSDC"),
    venue: str = typer.Option("binance_spot", help="Venue name as defined in configs"),
) -> None:
    """Report that backfill is missing instead of leaving an empty database unexplained."""

    typer.echo(
        f"Backfill for {symbol} on {venue} is not implemented. "
        "Record data with: python -m scripts.run_ingest_binance_ws",
        err=True,
    )
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
