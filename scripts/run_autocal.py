"""Entrypoint for the auto-calibration loop."""
from __future__ import annotations

import asyncio

import typer

from calibration.gamma_auto import GammaAutoCalibrator
from calibration.glm_poisson import PoissonIntensityCalibrator
from calibration.spread_pi import SpreadPIController
from core.config import Settings

app = typer.Typer(help="Tune strategy parameters using recorded fills and exposures.")


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol, e.g. BTCUSDT"),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
) -> None:
    """Run calibration routines sequentially."""

    async def _run() -> None:
        settings = Settings.load(venue, symbol=symbol)
        gamma = GammaAutoCalibrator(settings=settings, symbol=symbol)
        poisson = PoissonIntensityCalibrator(settings=settings, symbol=symbol)
        spread_pi = SpreadPIController(settings=settings, symbol=symbol)
        await gamma.run()
        await poisson.run()
        await spread_pi.run()

    asyncio.run(_run())


if __name__ == "__main__":
    app()
