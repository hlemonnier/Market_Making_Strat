"""Quick CLI to scan KPI runs and print aggregate stats."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
KPI_DIR = ROOT / "logs" / "kpi"


@dataclass
class RunInfo:
    path: Path
    started_at: datetime
    symbol: str
    mode: str
    pnl_net: float
    maker_share: float
    cancels_per_min: float
    status: str


def _load_runs(limit: int | None) -> list[RunInfo]:
    runs: list[RunInfo] = []
    if not KPI_DIR.exists():
        return runs
    for entry in sorted(KPI_DIR.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        summary_path = entry / "summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        meta = summary.get("meta", {})
        strategy = summary.get("strategy", {})
        quality = summary.get("quality", {})
        started_at = meta.get("started_at")
        try:
            started_dt = (
                datetime.fromisoformat(started_at.replace("Z", "+00:00"))
                if isinstance(started_at, str)
                else datetime.min
            )
        except Exception:
            started_dt = datetime.min
        runs.append(
            RunInfo(
                path=entry,
                started_at=started_dt,
                symbol=str(meta.get("symbol")),
                mode=str(meta.get("mode")),
                pnl_net=float(summary.get("pnl", {}).get("pnl_net", 0.0)),
                maker_share=float(strategy.get("maker_share_pct") or 0.0),
                cancels_per_min=float(strategy.get("cancels_per_min") or 0.0),
                status=str(quality.get("status", "UNKNOWN")),
            )
        )
    runs.sort(key=lambda info: info.started_at, reverse=True)
    if limit is not None:
        return runs[:limit]
    return runs


def _format_row(info: RunInfo) -> str:
    timestamp = (
        info.started_at.strftime("%Y-%m-%d %H:%M:%S") if info.started_at != datetime.min else "-"
    )
    return (
        f"{timestamp}  {info.symbol:<10} {info.mode:<6} "
        f"PNL {info.pnl_net:>10.2f}  maker% {info.maker_share:>6.2f}  "
        f"cxl/min {info.cancels_per_min:>6.2f}  status {info.status:<5}  {info.path.name}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List KPI runs stored under logs/kpi/")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of runs to show")
    parser.add_argument(
        "--status", choices=["PASS", "WARN", "FAIL", "all"], default="all", help="Filter by status"
    )
    args = parser.parse_args(argv)

    runs = _load_runs(args.limit)
    if args.status != "all":
        runs = [run for run in runs if run.status.upper() == args.status]

    if not runs:
        print("No KPI runs found.")
        return 0

    print("Run summary (latest first):")
    for info in runs:
        print(_format_row(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
