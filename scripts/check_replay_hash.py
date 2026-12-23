"""Verify deterministic replay outputs by hashing KPI artefacts."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import typer

DEFAULT_BASELINE = Path("configs/baselines/nightly_replay.json")
_RUN_IDENTIFIERS = {"id", "order_id", "run_id"}

app = typer.Typer(help="Compare nightly replay artefacts against a stored baseline hash.")


def _hash_bytes(payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(payload)
    return digest.hexdigest()


def _hash_summary(summary_path: Path) -> str:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    pnl_section = data.get("pnl", {})
    # Canonicalise JSON to keep hash stable across key ordering differences.
    payload = json.dumps(pnl_section, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _hash_bytes(payload.encode("utf-8"))


def _hash_fills(path: Path) -> str:
    """Hash the trades only. Row, order and run identifiers are new in every run."""

    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = [
            {key: value for key, value in row.items() if key not in _RUN_IDENTIFIERS}
            for row in csv.DictReader(fh)
        ]
    return _hash_bytes(json.dumps(rows, sort_keys=True).encode("utf-8"))


def _load_baseline(path: Path) -> Dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_baseline(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


@app.command()
def main(
    summary_path: Path = typer.Argument(..., help="Path to the replay summary.json artefact."),
    fills_path: Path = typer.Option(
        None,
        "--fills",
        help="Optional CSV export of fills; hashed alongside the summary when provided.",
    ),
    baseline_path: Path = typer.Option(
        DEFAULT_BASELINE,
        "--baseline",
        help="Location used to load and store the reference hashes.",
    ),
    update_baseline: bool = typer.Option(
        False,
        "--update-baseline",
        help="Persist the freshly computed digests instead of comparing with the baseline.",
    ),
) -> None:
    """Check replay determinism by comparing summary/fill hashes to a baseline."""

    if not summary_path.exists():
        raise typer.BadParameter(f"Missing summary artefact: {summary_path}")
    if fills_path is not None and not fills_path.exists():
        raise typer.BadParameter(f"Missing fills export: {fills_path}")

    summary_hash = _hash_summary(summary_path)
    fills_hash = _hash_fills(fills_path) if fills_path is not None else None

    payload: Dict[str, object] = {
        "summary_sha256": summary_hash,
        "fills_sha256": fills_hash,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "summary_path": str(summary_path),
    }
    if fills_path is not None:
        payload["fills_path"] = str(fills_path)

    baseline = _load_baseline(baseline_path)
    if update_baseline or baseline is None:
        _write_baseline(baseline_path, payload)
        typer.echo(f"Baseline updated at {baseline_path}")
        raise typer.Exit(code=0)

    mismatches: dict[str, tuple[str | None, str | None]] = {}
    if baseline.get("summary_sha256") != summary_hash:
        mismatches["summary"] = (baseline.get("summary_sha256"), summary_hash)
    if fills_hash is not None:
        if baseline.get("fills_sha256") != fills_hash:
            mismatches["fills"] = (baseline.get("fills_sha256"), fills_hash)

    if mismatches:
        typer.echo("Determinism check failed:")
        for artefact, (expected, actual) in mismatches.items():
            typer.echo(f" - {artefact}: expected {expected}, got {actual}")
        raise typer.Exit(code=1)

    typer.echo("Replay artefacts match the baseline.")


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    app()
