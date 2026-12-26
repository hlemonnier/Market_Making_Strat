"""Does the filtered SOLUSDC quoter of March 2024 make money on quotes recorded live?

The rule was fixed before the first of these days: ``docs/research/solusdc_live_test.md``. Record the
quotes with ``scripts/record_quotes_modal.py``, download them, then run this once.

    modal volume get solusdc-quotes / logs/solusdc-quotes
    python -m scripts.solusdc_live_test --recorded logs/solusdc-quotes --workers 2
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import typer
from scipy import stats  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from research.fill_edge.model import Ridge  # noqa: E402
from research.fill_edge.recorded import convert_day  # noqa: E402
from research.fill_edge.study import (  # noqa: E402
    Setting,
    days_between,
    replay,
    summarise,
    train,
)

MARKET, SISTER = "SOLUSDC", "SOLUSDT"
RECORDED = days_between(date(2026, 12, 26), date(2027, 1, 24))
FIT, CHOICE, TEST = RECORDED[:10], RECORDED[10:15], RECORDED[15:]
MAX_HOLE_SECONDS = 7_200
MIN_FILLS_A_DAY = 10
MODEL_2024 = ROOT / "configs/research/solusdc_2024_model.json"
SETTING_2024 = Setting(start_bps=0.3, reduce_bps=0.1)
CHOICES = [
    Setting(start_bps=start, reduce_bps=reduce)
    for start, reduce in product((0.0, 0.1, 0.2, 0.3, 0.5), (0.1, 0.4))
]
ALWAYS_ON = [Setting(start_bps=None), Setting(start_bps=None, queue_share=0.0)]

app = typer.Typer(help=__doc__, add_completion=False)


def load_model(path: Path) -> Ridge:
    saved = json.loads(path.read_text())
    return Ridge(saved["intercept"], np.array(list(saved["weights"].values())))


def lower_bound(usd: np.ndarray) -> float:
    """One-sided 97.5% bound of the mean of daily results."""

    error = usd.std(ddof=1) / np.sqrt(len(usd))
    return float(usd.mean() - stats.t.ppf(0.975, len(usd) - 1) * error)


def verdict(rows: pl.DataFrame) -> tuple[str, float, float]:
    """The rule of the plan for one setting at a fee of 0, with the two bounds in USD a day."""

    held, pnl = rows["held_60000ms_usd"].to_numpy(), rows["gross_usd"].to_numpy()
    bounds = lower_bound(held), lower_bound(pnl)
    answer = "rejected"
    if rows["fills"].to_numpy().mean() >= MIN_FILLS_A_DAY and bounds[0] > 0 and pnl.mean() > 0:
        answer = "confirmed" if bounds[1] > 0 else "open"
    return answer, *bounds


@app.command()
def main(
    recorded: Path = typer.Option(ROOT / "logs/solusdc-quotes", help="Files of the recorder."),
    data: Path = typer.Option(ROOT / "logs/solusdc-live", help="Compact copies of the days."),
    out: Path = typer.Option(ROOT / "logs/solusdc_live_test.csv", help="One row per day."),
    workers: int = typer.Option(1, min=1),
    check_only: bool = typer.Option(
        False,
        "--check-only",
        help="Check coverage without fitting, replaying or writing a verdict.",
    ),
) -> None:
    quality = pl.concat([convert_day((MARKET, SISTER), day, recorded, data) for day in RECORDED])
    # A busy feed can mask a missing symbol. Only replay files that this conversion
    # produced for both markets, never an old cache or a fallback archive download.
    missing = quality.filter(~pl.col("usable"))
    for day, symbol in missing.select("day", "symbol").iter_rows():
        typer.echo(f"{day} {symbol}: no usable quotes or market trades")
    bad = set(missing["day"]) | set(
        quality.filter(pl.col("hole_seconds") > MAX_HOLE_SECONDS)["day"]
    )
    fit, choice, test = ([d for d in days if d not in bad] for days in (FIT, CHOICE, TEST))
    typer.echo(f"Usable days: {len(fit)} fit, {len(choice)} selection, {len(test)} test")
    if check_only:
        with pl.Config(tbl_rows=-1, tbl_cols=-1):
            typer.echo(quality)
        return
    if not fit or not choice or len(test) < 2:
        raise typer.BadParameter(
            "Insufficient recording coverage. Check both markets with --check-only. "
            "Fitting and selection each need a day and the confidence bounds need two test days."
        )
    if datetime.now(timezone.utc).date() <= RECORDED[-1]:
        raise typer.BadParameter(
            "The recording period is still open. Use --check-only until it ends."
        )
    key = SETTING_2024.model_key()

    old = {key: load_model(MODEL_2024)}
    everything = [SETTING_2024, *ALWAYS_ON]
    frozen = replay(MARKET, fit + choice + test, everything, old, data, workers=workers)

    first = {key: train(MARKET, SETTING_2024, data, days=fit, workers=workers)}
    trials = summarise(replay(MARKET, choice, CHOICES, first, data, workers=workers), 0.0)
    chosen = CHOICES[int(np.argmax(trials["held_usd_day"].to_numpy()))]
    final = {key: train(MARKET, SETTING_2024, data, days=fit + choice, workers=workers)}
    refitted = replay(MARKET, test, [chosen], final, data, workers=workers)

    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        frozen.with_columns(model=pl.lit("2024")),
        refitted.with_columns(model=pl.lit("refitted")),
    ]
    pl.concat(parts, how="vertical_relaxed").write_csv(out)
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=240, float_precision=2):
        typer.echo(quality)
        typer.echo(
            f"Excluded for missing data or more than {MAX_HOLE_SECONDS} s of holes: {sorted(bad) or 'none'}"
        )
        for name, table in (
            ("2024 model, then always on at the back and at the front", summarise(frozen, 0.0)),
            ("Choice of the refitted setting", trials),
            ("Refitted", summarise(refitted, 0.0)),
        ):
            shown = ["start_bps", "reduce_bps", "queue_share", "days", "fills_day", "notional_day"]
            shown += [c for c in table.columns if c.startswith(("pnl_", "held_"))]
            typer.echo(f"{name}\n{table.select(shown)}")
    with_2024_model = frozen.filter(pl.col("start_bps") == SETTING_2024.start_bps)
    for name, rows in {"2024 model": with_2024_model, "Refitted": refitted}.items():
        answer, held, pnl = verdict(rows)
        typer.echo(f"{name}: {answer} (bounds: fills {held:+.1f} USD a day, PnL {pnl:+.1f})")


if __name__ == "__main__":
    app()
