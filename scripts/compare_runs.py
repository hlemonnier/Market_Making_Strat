"""CLI to compare KPI summaries between two runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import typer

app = typer.Typer(help="Compare KPI summary JSON files produced by the simulator.")

Number = float


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    return isinstance(value, (int, float))


def _flatten(
    data: Dict[str, Any],
    *,
    prefix: str = "",
    numeric: Dict[str, Number],
    textual: Dict[str, str | None],
) -> None:
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            _flatten(value, prefix=path, numeric=numeric, textual=textual)
            continue
        if _is_number(value):
            numeric[path] = float(value)
            continue
        if value is None:
            textual[path] = None
        elif isinstance(value, (str, list, tuple)):
            textual[path] = str(value)
        else:
            textual[path] = repr(value)


def _collect_metrics(payload: Dict[str, Any]) -> Tuple[Dict[str, Number], Dict[str, str | None]]:
    numeric: Dict[str, Number] = {}
    textual: Dict[str, str | None] = {}
    _flatten(payload, numeric=numeric, textual=textual)
    return numeric, textual


def _fmt_number(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    abs_value = abs(value)
    if abs_value >= 1_000_000 or (abs_value > 0 and abs_value < 1e-4):
        return f"{value:.6e}"
    if abs_value >= 100:
        return f"{value:,.2f}"
    return f"{value:.4f}"


def _match_filters(metric: str, filters: Iterable[str]) -> bool:
    filters = list(filters)
    if not filters:
        return True
    metric_lower = metric.lower()
    return any(token.lower() in metric_lower for token in filters)


@app.command()
def main(
    baseline: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to baseline summary.json"
    ),
    candidate: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to candidate summary.json"
    ),
    threshold: float = typer.Option(
        0.0, help="Minimum absolute delta to display (same units as metric)."
    ),
    limit: int = typer.Option(
        0,
        help="Show only the top-N metrics by absolute delta (0 means no limit).",
    ),
    alphabetical: bool = typer.Option(
        False,
        "--alphabetical",
        help="Sort metrics alphabetically instead of by absolute delta.",
    ),
    include: List[str] = typer.Option(
        [],
        "--include",
        help="Display only metrics containing one of these substrings (case-insensitive).",
    ),
) -> None:
    """Compare two KPI summaries and highlight numeric deltas."""

    baseline_payload = json.loads(baseline.read_text(encoding="utf-8"))
    candidate_payload = json.loads(candidate.read_text(encoding="utf-8"))

    base_numeric, base_text = _collect_metrics(baseline_payload)
    cand_numeric, cand_text = _collect_metrics(candidate_payload)

    metrics = sorted(set(base_numeric) | set(cand_numeric))

    rows: list[tuple[str, float | None, float | None, float | None, float | None]] = []
    for metric in metrics:
        if not _match_filters(metric, include):
            continue
        base_val = base_numeric.get(metric)
        cand_val = cand_numeric.get(metric)
        if base_val is None and cand_val is None:
            continue
        if base_val is None or cand_val is None:
            delta = None
        else:
            delta = cand_val - base_val
            if abs(delta) < threshold:
                continue
        delta_pct = None
        if delta is not None and base_val not in (None, 0.0):
            delta_pct = (delta / base_val) * 100.0
        rows.append((metric, base_val, cand_val, delta, delta_pct))

    if not alphabetical:
        rows.sort(key=lambda item: 0.0 if item[3] is None else -abs(item[3]))
    else:
        rows.sort(key=lambda item: item[0])

    if limit > 0:
        rows = rows[:limit]

    header = f"{'Metric':<55} {'Baseline':>14} {'Candidate':>14} {'Delta':>14} {'Delta%':>10}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for metric, base_val, cand_val, delta, delta_pct in rows:
        typer.echo(
            f"{metric:<55}"
            f"{_fmt_number(base_val):>14}"
            f"{_fmt_number(cand_val):>14}"
            f"{_fmt_number(delta):>14}"
            f"{_fmt_number(delta_pct):>10}"
        )

    differences: list[tuple[str, str | None, str | None]] = []
    text_keys = sorted(set(base_text) | set(cand_text))
    for key in text_keys:
        if not _match_filters(key, include):
            continue
        base_val = base_text.get(key)
        cand_val = cand_text.get(key)
        if base_val == cand_val:
            continue
        differences.append((key, base_val, cand_val))

    if differences:
        typer.echo()
        typer.echo("Textual differences:")
        for key, base_val, cand_val in differences:
            typer.echo(f" - {key}: baseline={base_val!r}, candidate={cand_val!r}")


if __name__ == "__main__":
    app()
