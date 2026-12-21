"""Simple KPI guardrail checker used by observability alerts."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Raise a non-zero exit code when KPI artefacts signal issues.")


def _parse_ts(value: str) -> datetime:
    text = value.strip()
    if not text:
        raise ValueError("Empty timestamp cell")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _compute_recent_maker_share(fills_path: Path, window_minutes: int) -> Optional[float]:
    if not fills_path.exists():
        return None
    with fills_path.open("r", newline="", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    if not reader:
        return None
    timestamps = [_parse_ts(row["ts"]) for row in reader if row.get("ts")]
    if not timestamps:
        return None
    max_ts = max(timestamps)
    window_start = max_ts - timedelta(minutes=window_minutes)
    maker_qty = 0.0
    total_qty = 0.0
    for row in reader:
        ts_str = row.get("ts")
        if not ts_str:
            continue
        ts = _parse_ts(ts_str)
        if ts < window_start:
            continue
        qty = float(row.get("qty", 0.0))
        total_qty += qty
        if (row.get("liquidity") or "").upper() == "MAKER":
            maker_qty += qty
    if total_qty <= 0:
        return None
    return 100.0 * maker_qty / total_qty


@app.command()
def main(
    summary_path: Path = typer.Argument(
        ..., help="Path to summary.json produced by KPI aggregator."
    ),
    fills_path: Path = typer.Option(
        None,
        "--fills",
        help="Optional fills.csv export used to compute rolling maker share.",
    ),
    maker_threshold: float = typer.Option(50.0, help="Minimum acceptable maker share percentage."),
    window_minutes: int = typer.Option(
        15, help="Window (minutes) for rolling maker share evaluation."
    ),
) -> None:
    """Exit with code 2 when KPI constraints are violated."""

    if not summary_path.exists():
        raise typer.BadParameter(f"Missing summary artefact: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    quality = summary.get("quality", {})
    status = (quality.get("status") or "").upper()
    if status == "FAIL":
        typer.echo("KPI summary reports status=FAIL")
        raise typer.Exit(code=2)

    maker_share_recent = None
    if fills_path is not None:
        maker_share_recent = _compute_recent_maker_share(fills_path, window_minutes)

    if maker_share_recent is not None and maker_share_recent < maker_threshold:
        typer.echo(
            f"Maker share over last {window_minutes} min is {maker_share_recent:.2f}% < {maker_threshold:.2f}%"
        )
        raise typer.Exit(code=2)

    typer.echo("KPI artefacts within thresholds.")


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    app()
