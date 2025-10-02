"""Run KPI aggregation utilities."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable


def _iso(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class KPISummary:
    payload: dict[str, Any]
    output_dir: Path


class KPIAggregator:
    """Collect and compute KPIs for a strategy run."""

    def __init__(
        self,
        *,
        repo,
        run_uuid: str,
        symbol: str,
        venue: str,
        mode: str,
        started_at: datetime,
        ended_at: datetime,
        duration_s: float,
        config: dict[str, Any],
        qmax: float,
        ttl_ms: float,
        refresh_ms: int,
        min_spread_ticks: int,
        max_spread_ticks: int,
    ) -> None:
        self.repo = repo
        self.run_uuid = run_uuid
        self.symbol = symbol
        self.venue = venue
        self.mode = mode
        self.started_at = started_at
        self.ended_at = ended_at
        self.duration_s = duration_s
        self.config = config
        self.qmax = qmax
        self.ttl_ms = ttl_ms
        self.refresh_ms = refresh_ms
        self.min_spread_ticks = min_spread_ticks
        self.max_spread_ticks = max_spread_ticks

    async def compute(self, output_dir: Path) -> KPISummary:
        orders = await self.repo.fetch_orders_by_run(self.run_uuid)
        fills = await self.repo.fetch_fills_by_run(self.run_uuid)
        exposures = await self.repo.fetch_exposures_by_run(self.run_uuid)
        bbo_rows = await self.repo.fetch_bbo_rows(self.symbol, start_ts=self.started_at, end_ts=self.ended_at)
        run_row = await self.repo.get_run(self.run_uuid)

        summary = {
            "run_id": self.run_uuid,
            "meta": self._meta_section(run_row),
            "market": self._market_section(bbo_rows),
            "strategy": self._strategy_section(orders, exposures, fills),
            "pnl": self._pnl_section(fills, bbo_rows),
            "latency_engine_hazard": self._latency_section(),
            "params": self._params_section(),
            "quality": self._quality_section(bbo_rows),
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        self._export_csv(output_dir / "orders.csv", orders)
        self._export_csv(output_dir / "fills.csv", fills)
        self._export_csv(output_dir / "exposures.csv", exposures)

        return KPISummary(payload=summary, output_dir=output_dir)

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------
    def _meta_section(self, run_row: dict[str, Any] | None) -> dict[str, Any]:
        replay_cfg = self.config.get("replay", {}) if self.mode == "replay" else {}
        meta = {
            "mode": self.mode,
            "symbol": self.symbol,
            "venue": self.venue,
            "started_at": _iso(self.started_at),
            "ended_at": _iso(self.ended_at),
            "duration_s": self.duration_s,
            "deterministic": bool(self.config.get("deterministic", {}).get("enable", True)),
            "global_seed": self.config.get("global_seed"),
            "hazard_mode": self.config.get("hazard_mode"),
            "hazard_fit_id": run_row.get("hazard_fit_id") if run_row else None,
            "code_rev": run_row.get("code_rev") if run_row else None,
            "config_hash": run_row.get("config_hash") if run_row else None,
            "replay_from": _iso(replay_cfg.get("from")) if replay_cfg else None,
            "replay_to": _iso(replay_cfg.get("to")) if replay_cfg else None,
            "replay_speed": replay_cfg.get("speed"),
        }
        return meta

    def _market_section(self, bbo_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not bbo_rows:
            return {
                "spread_ticks_mean": None,
                "spread_ticks_p50": None,
                "spread_ticks_p95": None,
                "mid_sigma_ewma": None,
                "mid_sigma_realized": None,
                "depth_best_bid_mean": None,
                "depth_best_ask_mean": None,
                "ofi_mean": None,
                "imbalance_mean": None,
                "l2_diffs_count": None,
                "resync_count": 0,
                "crossed_book_count": 0,
            }

        spreads = []
        mids = []
        crossed = 0
        for row in bbo_rows:
            bid = float(row.get("bid", 0) or 0)
            ask = float(row.get("ask", 0) or 0)
            if bid <= 0 or ask <= 0:
                continue
            if bid >= ask:
                crossed += 1
            spread_ticks = (ask - bid) / max(self.config.get("tick_size", 0.01), 1e-12)
            spreads.append(spread_ticks)
            mids.append((ask + bid) / 2.0)

        spread_mean = _safe_mean(spreads)
        spread_p50 = _percentile(spreads, 50)
        spread_p95 = _percentile(spreads, 95)

        sigma_ewma = _safe_mean(self.config.get("sigma_history", []) or [])
        if not sigma_ewma and spreads:
            sigma_ewma = _realized_vol(mids)

        return {
            "spread_ticks_mean": spread_mean,
            "spread_ticks_p50": spread_p50,
            "spread_ticks_p95": spread_p95,
            "mid_sigma_ewma": sigma_ewma,
            "mid_sigma_realized": _realized_vol(mids),
            "depth_best_bid_mean": None,
            "depth_best_ask_mean": None,
            "ofi_mean": None,
            "imbalance_mean": None,
            "l2_diffs_count": None,
            "resync_count": 0,
            "crossed_book_count": crossed,
        }

    def _strategy_section(
        self,
        orders: list[dict[str, Any]],
        exposures: list[dict[str, Any]],
        fills: list[dict[str, Any]],
    ) -> dict[str, Any]:
        duration_min = max(self.duration_s / 60.0, 1e-6)
        canceled = sum(1 for order in orders if (order.get("status") or "").upper() == "CANCELED")
        orders_submitted = len(orders)
        orders_replaced = None
        cancels_per_min = canceled / duration_min if orders_submitted else 0.0
        maker_qty = sum(float(f["qty"]) for f in fills if (f.get("liquidity") or "").upper() == "MAKER")
        taker_qty = sum(float(f["qty"]) for f in fills if (f.get("liquidity") or "").upper() == "TAKER")
        maker_share = _ratio_pct(maker_qty, maker_qty + taker_qty)
        maker_vwap = _vwap([f for f in fills if (f.get("liquidity") or "").upper() == "MAKER"])
        taker_vwap = _vwap([f for f in fills if (f.get("liquidity") or "").upper() == "TAKER"])

        exposure_stats = _exposure_metrics(exposures)

        return {
            "exposures_count": len(exposures),
            "time_exposed_s_total": exposure_stats["time_total"],
            "time_exposed_s_p50": exposure_stats["time_p50"],
            "fill_ratio_by_delta": exposure_stats["fill_ratio_by_delta"],
            "avg_ttf_ms_by_delta": None,
            "orders_submitted": orders_submitted,
            "orders_canceled": canceled,
            "orders_replaced": orders_replaced,
            "cancels_per_min": cancels_per_min,
            "replace_efficiency_pct": None,
            "fills_count": len(fills),
            "maker_qty": maker_qty,
            "taker_qty": taker_qty,
            "maker_share_pct": maker_share,
            "maker_vwap": maker_vwap,
            "taker_vwap": taker_vwap,
            "avg_partial_fill_size": None,
        }

    def _pnl_section(self, fills: list[dict[str, Any]], bbo_rows: list[dict[str, Any]]) -> dict[str, Any]:
        cash = 0.0
        inventory = 0.0
        fees_total = 0.0
        maker_fees = 0.0
        taker_fees = 0.0
        equity_max = 0.0
        drawdown = 0.0
        inventory_path: list[float] = []

        fills_sorted = sorted(fills, key=lambda f: f.get("ts"))
        for row in fills_sorted:
            qty = float(row.get("qty", 0))
            price = float(row.get("px", 0))
            fee = float(row.get("fee", 0))
            side = row.get("side")
            liquidity = (row.get("liquidity") or "").upper()
            if side and side.upper() == OrderSide.BUY.name:
                cash -= price * qty
                inventory += qty
            else:
                cash += price * qty
                inventory -= qty
            cash -= fee
            fees_total += fee
            if liquidity == "MAKER":
                maker_fees += fee
            else:
                taker_fees += fee

            equity = cash + inventory * price
            equity_max = max(equity_max, equity)
            drawdown = min(drawdown, equity - equity_max)
            inventory_path.append(inventory)

        last_mid = _last_mid(bbo_rows)
        pnl_realized = cash
        pnl_unrealized = inventory * last_mid if last_mid is not None else 0.0
        pnl_net = pnl_realized + pnl_unrealized

        inventory_mean = _safe_mean(inventory_path)
        inventory_stdev = _safe_stdev(inventory_path)
        inventory_max_abs = max((abs(v) for v in inventory_path), default=0.0)
        inventory_breaches = sum(1 for v in inventory_path if abs(v) > self.qmax)

        sharpe_like = pnl_net / math.sqrt(self.duration_s) if self.duration_s > 0 else None

        return {
            "pnl_realized": pnl_realized,
            "pnl_unrealized_marked": pnl_unrealized,
            "fees_total": fees_total,
            "fees_maker": maker_fees,
            "fees_taker": taker_fees,
            "pnl_net": pnl_net,
            "drawdown_max": drawdown,
            "sharpe_like": sharpe_like,
            "inventory_mean": inventory_mean,
            "inventory_stdev": inventory_stdev,
            "inventory_max_abs": inventory_max_abs,
            "inventory_breaches": inventory_breaches,
        }

    def _latency_section(self) -> dict[str, Any]:
        return {
            "lat_place_ms_p50": None,
            "lat_place_ms_p95": None,
            "lat_cancel_ms_p50": None,
            "lat_cancel_ms_p95": None,
            "engine_dt_ms_mean": None,
            "events_processed": None,
            "hazard": {
                "mode": self.config.get("hazard_mode"),
                "rho_min": None,
                "rho_max": None,
                "rho_mean": None,
                "ttf_mae_ms_pred_vs_obs": None,
                "fr_abs_error_pp_by_delta": None,
            },
        }

    def _params_section(self) -> dict[str, Any]:
        params_cfg = self.config.get("params", {})
        return {
            "gamma": params_cfg.get("gamma"),
            "tau": params_cfg.get("tau"),
            "spread_scale": params_cfg.get("spread_scale"),
            "sigma_ewma_last": params_cfg.get("sigma"),
            "qmax": self.qmax,
            "ttl_ms": self.ttl_ms,
            "refresh_ms": self.refresh_ms,
            "min_spread_ticks": self.min_spread_ticks,
            "max_spread_ticks": self.max_spread_ticks,
        }

    def _quality_section(self, market_section: dict[str, Any]) -> dict[str, Any]:
        issues: list[str] = []
        status = "PASS"
        if market_section.get("crossed_book_count"):
            issues.append("crossed_book_detected")
            status = "FAIL"
        if market_section.get("spread_ticks_p95") and market_section["spread_ticks_p95"] > self.max_spread_ticks:
            issues.append("spread_outlier")
            status = "WARN" if status != "FAIL" else status

        return {
            "data_quality_ok": status != "FAIL",
            "issues": issues,
            "status": status,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _export_csv(self, path: Path, rows: Iterable[dict[str, Any]]) -> None:
        rows = list(rows)
        if not rows:
            return
        keys = sorted(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(_stringify(row))


def _stringify(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in row.items():
        if isinstance(value, datetime):
            out[key] = _iso(value)
        else:
            out[key] = value
    return out


def _safe_mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _safe_stdev(values: Iterable[float]) -> float | None:
    values = list(values)
    if len(values) < 2:
        return 0.0 if values else None
    return pstdev(values)


def _percentile(values: Iterable[float], pct: float) -> float | None:
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * pct / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return values[int(k)]
    return values[f] * (c - k) + values[c] * (k - f)


def _ratio_pct(num: float, denom: float) -> float | None:
    if denom <= 0:
        return None
    return (num / denom) * 100.0


def _vwap(fills: list[dict[str, Any]]) -> float | None:
    if not fills:
        return None
    num = sum(float(f.get("px", 0)) * float(f.get("qty", 0)) for f in fills)
    denom = sum(float(f.get("qty", 0)) for f in fills)
    if denom <= 0:
        return None
    return num / denom


def _exposure_metrics(exposures: list[dict[str, Any]]) -> dict[str, Any]:
    if not exposures:
        return {"time_total": 0.0, "time_p50": None, "fill_ratio_by_delta": {}}

    durations = [float(row.get("time_exposed", 0.0)) for row in exposures]
    time_total = sum(durations)
    time_p50 = _percentile(durations, 50)
    ratios = {}
    for row in exposures:
        delta = str(row.get("delta_ticks"))
        time_exp = float(row.get("time_exposed", 0.0))
        fills_qty = float(row.get("fills_qty", 0.0))
        ratio = fills_qty / time_exp if time_exp > 0 else 0.0
        ratios[delta] = ratio
    return {"time_total": time_total, "time_p50": time_p50, "fill_ratio_by_delta": ratios}


def _realized_vol(mids: list[float]) -> float | None:
    if len(mids) < 2:
        return None
    returns = []
    for prev, curr in zip(mids[:-1], mids[1:]):
        if prev > 0:
            returns.append((curr - prev) / prev)
    if not returns:
        return None
    variance = sum(r * r for r in returns) / len(returns)
    return math.sqrt(variance)


def _last_mid(bbo_rows: list[dict[str, Any]]) -> float | None:
    for row in reversed(bbo_rows):
        bid = float(row.get("bid", 0) or 0)
        ask = float(row.get("ask", 0) or 0)
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
    return None

