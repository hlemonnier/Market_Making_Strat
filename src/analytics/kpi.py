"""Run KPI aggregation utilities."""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Iterable, Mapping, Sequence

from analytics.report import AverageCostPosition, render_html_report
from core.types import OrderSide

LOGGER = logging.getLogger(__name__)

# sharpe_like samples equity every minute: long against the life of a quote (seconds), and an
# hour still gives 60 changes. With fewer than 10 the ratio is mostly noise.
SHARPE_STEP = timedelta(seconds=60)
SHARPE_MIN_CHANGES = 10


def _iso(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _to_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    try:
        return float(text)
    except ValueError:
        return 0.0


def _safe_mean(values: Iterable[float]) -> float | None:
    seq = [float(v) for v in values if v is not None]
    if not seq:
        return None
    return sum(seq) / len(seq)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    data = sorted(values)
    if len(data) == 1:
        return data[0]
    k = (len(data) - 1) * pct / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return data[int(k)]
    return data[f] * (c - k) + data[c] * (k - f)


def _ratio_pct(num: float, denom: float) -> float | None:
    if denom <= 0:
        return None
    return (num / denom) * 100.0


def _vwap(fills: Iterable[Mapping[str, Any]]) -> float | None:
    total_qty = 0.0
    notional = 0.0
    for row in fills:
        qty = _to_float(row.get("qty"))
        px = _to_float(row.get("px"))
        total_qty += qty
        notional += px * qty
    if total_qty <= 0:
        return None
    return notional / total_qty


def _realized_vol(mids: Sequence[tuple[datetime, float]]) -> float | None:
    """Return the volatility of the mid per square root of a second.

    The mid is read every second from the first quote to the last, so the number of quotes
    per second does not matter. ``mid_sigma_ewma`` has the same unit.
    """

    if not mids:
        return None
    start = mids[0][0]
    seconds = math.floor((mids[-1][0] - start).total_seconds())
    if seconds < 1:
        return None
    # A quote is read at the next full second, unless a later one comes first. Seconds without
    # a new quote have a return of 0.
    sampled: dict[int, float] = {}
    for ts, mid in mids:
        sampled[math.ceil((ts - start).total_seconds())] = mid
    values = [mid for second, mid in sampled.items() if second <= seconds]
    squares = sum(math.log(after / before) ** 2 for before, after in zip(values, values[1:]))
    return math.sqrt(squares / seconds)


def _order_flow_imbalance(
    before: tuple[float, float, float, float], after: tuple[float, float, float, float]
) -> float:
    """Return the net quantity that one update added in favour of buyers.

    Quotes are ``(bid, bid_sz, ask, ask_sz)``. This is the best-level definition of Cont,
    Kukanov and Stoikov, as in the FeatureExtractor of the strategy.
    """

    bid, bid_sz, ask, ask_sz = before
    new_bid, new_bid_sz, new_ask, new_ask_sz = after
    flow = 0.0
    if new_bid >= bid:
        flow += new_bid_sz
    if new_bid <= bid:
        flow -= bid_sz
    if new_ask <= ask:
        flow -= new_ask_sz
    if new_ask >= ask:
        flow += ask_sz
    return flow


def _mids(bbo_rows: Iterable[Mapping[str, Any]]) -> list[tuple[datetime, float]]:
    """Return the time and mid of every two-sided quote."""

    mids: list[tuple[datetime, float]] = []
    for row in bbo_rows:
        bid = _to_float(row.get("bid"))
        ask = _to_float(row.get("ask"))
        if bid > 0 and ask > 0:
            mids.append((row["ts"], (bid + ask) / 2.0))
    return mids


def _sharpe_like(equity: Sequence[float]) -> float | None:
    """Return the mean change of equity divided by its standard deviation.

    ``equity`` is sampled every ``SHARPE_STEP``. The ratio is per step: it is not annualised,
    and it only compares with ratios that use the same step.
    """

    changes = [after - before for before, after in zip(equity, equity[1:])]
    if len(changes) < SHARPE_MIN_CHANGES:
        return None
    mean, deviation = fmean(changes), stdev(changes)
    # Rounding leaves a tiny deviation when every change is the same.
    if deviation <= 1e-9 * abs(mean):
        return None
    return mean / deviation


def _time_weighted(
    path: Sequence[tuple[datetime, float]], start: datetime, end: datetime
) -> tuple[float | None, float | None]:
    """Return the mean and standard deviation over time of a value that starts at 0.

    ``path`` holds the time and result of each change, in order.
    """

    total = (end - start).total_seconds()
    if total <= 0:
        return None, None
    spans: list[tuple[float, float]] = []
    since, value = start, 0.0
    for ts, following in [*path, (end, 0.0)]:
        until = min(max(ts, since), end)
        spans.append((value, (until - since).total_seconds() / total))
        since, value = until, following
    mean = sum(value * weight for value, weight in spans)
    variance = sum((value - mean) ** 2 * weight for value, weight in spans)
    return mean, math.sqrt(variance)


def _last_bbo(bbo_rows: Sequence[Mapping[str, Any]]) -> tuple[float | None, float | None]:
    for row in reversed(bbo_rows):
        bid = _to_float(row.get("bid"))
        ask = _to_float(row.get("ask"))
        if bid > 0 and ask > 0:
            return bid, ask
    return None, None


def _ms_delta(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return max((end - start).total_seconds() * 1000.0, 0.0)


def _stringify(row: Mapping[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, datetime):
            converted[key] = _iso(value)
        else:
            converted[key] = value
    return converted


@dataclass(slots=True)
class KPISummary:
    payload: dict[str, Any]
    output_dir: Path
    console_lines: list[str] = field(default_factory=list)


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
        deterministic: bool,
        global_seed: str | None,
        hazard_mode: str | None,
        config: Mapping[str, Any],
        qmax: float,
        ttl_ms: float,
        refresh_ms: int,
        min_spread_ticks: int,
        max_spread_ticks: int,
        runtime_stats: Mapping[str, Any] | None = None,
        market_window: tuple[datetime, datetime] | None = None,
    ) -> None:
        """``market_window`` is the recorded period of a replay.

        It defaults to the period in which the session ran.
        """

        self.repo = repo
        self.run_uuid = run_uuid
        self.symbol = symbol.upper()
        self.venue = venue
        self.mode = mode
        self.started_at = started_at
        self.ended_at = ended_at
        self.deterministic = deterministic
        self.global_seed = global_seed
        self.hazard_mode = hazard_mode
        self.config = dict(config)
        self.qmax = qmax
        self.ttl_ms = ttl_ms
        self.refresh_ms = refresh_ms
        self.min_spread_ticks = min_spread_ticks
        self.max_spread_ticks = max_spread_ticks
        self.runtime_stats = dict(runtime_stats or {})
        self._market_start, self._market_end = market_window or (started_at, ended_at)
        self._duration_s = max((self._market_end - self._market_start).total_seconds(), 0.0)

    async def compute(self, output_dir: Path) -> KPISummary:
        orders = await self.repo.fetch_orders_by_run(self.run_uuid)
        fills = await self.repo.fetch_fills_by_run(self.run_uuid)
        exposures = await self.repo.fetch_exposures_by_run(self.run_uuid)
        bbo_rows = await self.repo.fetch_bbo_rows(
            self.symbol, start_ts=self._market_start, end_ts=self._market_end
        )
        run_row = await self.repo.get_run(self.run_uuid)
        l2_stats = await self.repo.count_l2_diff_events(
            self.symbol, start_ts=self._market_start, end_ts=self._market_end
        )

        if l2_stats and "l2_events_count" not in self.runtime_stats:
            self.runtime_stats["l2_events_count"] = l2_stats.get("diffs")

        meta = self._meta_section(run_row)
        market = self._market_section(bbo_rows, l2_stats)
        strategy = self._strategy_section(orders, exposures, fills)
        pnl = self._pnl_section(fills, bbo_rows)
        latency = self._latency_section(orders)
        params = self._params_section()
        quality = self._quality_section(market, strategy, latency)

        summary = {
            "run_id": self.run_uuid,
            "meta": meta,
            "market": market,
            "strategy": strategy,
            "pnl": pnl,
            "latency_engine_hazard": latency,
            "params": params,
            "quality": quality,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)

        meta["summary_path"] = str(summary_path)

        self._export_order_sample(output_dir / "orders.sample.csv", orders)
        fills_path = output_dir / "fills.csv"
        exposures_path = output_dir / "exposures.csv"
        self._export_csv(fills_path, fills)
        self._export_csv(exposures_path, exposures)

        try:
            render_html_report(
                summary=summary,
                fills=fills,
                exposures=exposures,
                output_path=output_dir / "report.html",
            )
        except Exception:  # pragma: no cover - the JSON summary is already written
            LOGGER.exception("Unable to render the HTML report")

        if quality.get("status") == "FAIL":
            fail_flag = output_dir / "FAIL"
            try:
                fail_flag.write_text("FAIL\n", encoding="utf-8")
            except OSError:
                pass

        console_lines = self._format_console_summary(summary)
        return KPISummary(payload=summary, output_dir=output_dir, console_lines=console_lines)

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------
    def _meta_section(self, run_row: Mapping[str, Any] | None) -> dict[str, Any]:
        replay_stats = self.runtime_stats.get("replay", {}) if self.mode == "replay" else {}
        hazard_fit_id = run_row.get("hazard_fit_id") if run_row else None
        code_rev = run_row.get("code_rev") if run_row else None
        config_hash = run_row.get("config_hash") if run_row else None
        hazard_mode = (
            self.hazard_mode
            or self.config.get("hazard_mode")
            or self.runtime_stats.get("hazard_mode")
        )
        return {
            "mode": self.mode,
            "symbol": self.symbol,
            "venue": self.venue,
            "started_at": _iso(self.started_at),
            "ended_at": _iso(self.ended_at),
            "duration_s": self._duration_s,
            "deterministic": self.deterministic,
            "global_seed": self.global_seed,
            "hazard_mode": hazard_mode,
            "hazard_fit_id": hazard_fit_id,
            "code_rev": code_rev,
            "config_hash": config_hash,
            "replay_from": _iso(replay_stats.get("from")) if replay_stats else None,
            "replay_to": _iso(replay_stats.get("to")) if replay_stats else None,
            "replay_speed": replay_stats.get("speed"),
        }

    def _market_section(
        self,
        bbo_rows: Sequence[Mapping[str, Any]],
        l2_stats: Mapping[str, Any],
    ) -> dict[str, Any]:
        spreads: list[float] = []
        mids: list[tuple[datetime, float]] = []
        bid_sizes: list[float] = []
        ask_sizes: list[float] = []
        ofi_values: list[float] = []
        imbalance_values: list[float] = []
        previous: tuple[float, float, float, float] | None = None
        crossed = 0
        quote_cfg = (
            self.config.get("quote", {}) if isinstance(self.config.get("quote"), Mapping) else {}
        )
        symbol_meta = (
            quote_cfg.get("symbol_meta", {})
            if isinstance(quote_cfg.get("symbol_meta"), Mapping)
            else {}
        )
        base_tick_size = _to_float(
            symbol_meta.get("tick_size")
            or self.config.get("tick_size")
            or self.runtime_stats.get("tick_size")
            or 0.0
        )
        if base_tick_size <= 0:
            base_tick_size = 1.0
        for row in bbo_rows:
            bid = _to_float(row.get("bid"))
            ask = _to_float(row.get("ask"))
            if bid <= 0 or ask <= 0:
                continue
            if bid >= ask:
                crossed += 1
            spreads.append((ask - bid) / base_tick_size)
            mids.append((row["ts"], (ask + bid) / 2.0))
            bid_sizes.append(_to_float(row.get("bid_sz")))
            ask_sizes.append(_to_float(row.get("ask_sz")))
            bid_sz = bid_sizes[-1]
            ask_sz = ask_sizes[-1]
            best = (bid, bid_sz, ask, ask_sz)
            if previous is not None:
                ofi_values.append(_order_flow_imbalance(previous, best))
            previous = best
            depth_total = bid_sz + ask_sz
            if depth_total > 0:
                imbalance_values.append(bid_sz / depth_total)

        sigma_history = self.runtime_stats.get("sigma_history") or self.config.get("sigma_history")
        sigma_ewma = None
        if sigma_history:
            sigma_ewma = _safe_mean([_to_float(val) for val in sigma_history])

        market = {
            "spread_ticks_mean": _safe_mean(spreads),
            "spread_ticks_p50": _percentile(spreads, 50) if spreads else None,
            "spread_ticks_p95": _percentile(spreads, 95) if spreads else None,
            "mid_sigma_ewma": sigma_ewma,
            "mid_sigma_realized": _realized_vol(mids),
            "depth_best_bid_mean": _safe_mean(bid_sizes),
            "depth_best_ask_mean": _safe_mean(ask_sizes),
            "ofi_mean": _safe_mean(ofi_values),
            "imbalance_mean": _safe_mean(imbalance_values),
            "l2_diffs_count": int(l2_stats.get("diffs", 0)) if l2_stats else None,
            "resync_count": int(self.runtime_stats.get("resync_count", 0)),
            "crossed_book_count": crossed,
        }
        return market

    def _strategy_section(
        self,
        orders: Sequence[Mapping[str, Any]],
        exposures: Sequence[Mapping[str, Any]],
        fills: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        duration_min = max(self._duration_s / 60.0, 1e-6)
        orders_submitted = len(orders)
        canceled = sum(1 for order in orders if (order.get("status") or "").upper() == "CANCELED")
        rejected = sum(1 for order in orders if (order.get("status") or "").upper() == "REJECTED")
        cancels_per_min = canceled / duration_min if orders_submitted else 0.0

        maker_fills = [row for row in fills if (row.get("liquidity") or "").upper() == "MAKER"]
        taker_fills = [row for row in fills if (row.get("liquidity") or "").upper() == "TAKER"]
        maker_qty = sum(_to_float(row.get("qty")) for row in maker_fills)
        taker_qty = sum(_to_float(row.get("qty")) for row in taker_fills)
        total_qty = maker_qty + taker_qty
        maker_share_pct = _ratio_pct(maker_qty, total_qty)

        exposure_durations = [_to_float(row.get("time_exposed")) for row in exposures]
        exposures_total: dict[str, int] = {}
        exposures_filled: dict[str, int] = {}
        avg_fill_sizes: list[float] = []
        for row in exposures:
            delta = str(row.get("delta_ticks"))
            exposures_total[delta] = exposures_total.get(delta, 0) + 1
            fills_qty = _to_float(row.get("fills_qty"))
            fills_cnt = int(row.get("fills_cnt") or 0)
            if fills_cnt > 0:
                exposures_filled[delta] = exposures_filled.get(delta, 0) + 1
                if fills_qty > 0:
                    avg_fill_sizes.append(fills_qty / fills_cnt)
        fill_ratio_by_delta: dict[str, float] = {}
        for delta, total in exposures_total.items():
            filled = exposures_filled.get(delta, 0)
            fill_ratio_by_delta[delta] = filled / total if total > 0 else 0.0

        avg_ttf_ms_by_delta = self.runtime_stats.get("ttf_ms_by_delta", {})
        orders_replaced = int(self.runtime_stats.get("orders_replaced", 0))
        replace_filled = int(self.runtime_stats.get("orders_replaced_filled", 0))
        replace_efficiency_pct = (
            _ratio_pct(replace_filled, orders_replaced) if orders_replaced else None
        )
        replaces_saved = self.runtime_stats.get("replaces_saved")
        maker_share_window = self.runtime_stats.get("maker_share_pct_5m")
        toxicity_mean = self.runtime_stats.get("toxic_bps_500ms_mean")

        strategy = {
            "exposures_count": len(exposures),
            "time_exposed_s_total": sum(exposure_durations) if exposure_durations else 0.0,
            "time_exposed_s_p50": (
                _percentile(exposure_durations, 50) if exposure_durations else None
            ),
            "fill_ratio_by_delta": fill_ratio_by_delta,
            "avg_ttf_ms_by_delta": {str(k): v for k, v in avg_ttf_ms_by_delta.items()},
            "orders_submitted": orders_submitted,
            "orders_canceled": canceled,
            "orders_rejected": rejected,
            "orders_replaced": orders_replaced or None,
            "replaces_saved": replaces_saved if replaces_saved is not None else None,
            "cancels_per_min": cancels_per_min,
            "replace_efficiency_pct": replace_efficiency_pct,
            "fills_count": len(fills),
            "maker_qty": maker_qty,
            "taker_qty": taker_qty,
            "maker_share_pct": maker_share_pct,
            "maker_share_pct_5m": maker_share_window,
            "toxicity_bps_500ms_mean": toxicity_mean,
            "maker_vwap": _vwap(maker_fills),
            "taker_vwap": _vwap(taker_fills),
            "avg_partial_fill_size": _safe_mean(avg_fill_sizes),
        }
        return strategy

    def _pnl_section(
        self,
        fills: Sequence[Mapping[str, Any]],
        bbo_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        position = AverageCostPosition()
        fees_total = 0.0
        maker_fees = 0.0
        taker_fees = 0.0
        equity_max = 0.0
        drawdown = 0.0
        inventory_path: list[tuple[datetime, float]] = []

        # Equity is marked at the last mid, so it ends at pnl_net_mid. Quotes come before the
        # fills of the same instant. Fills older than the first quote are marked at their price.
        timeline: list[tuple[datetime, float, Mapping[str, Any] | None]] = [
            (ts, mid, None) for ts, mid in _mids(bbo_rows)
        ]
        timeline += [(row["ts"], _to_float(row.get("px")), row) for row in fills]
        timeline.sort(key=lambda entry: entry[0])

        quoted_mid: float | None = None
        equity = 0.0
        equity_samples = [equity]
        next_sample = self._market_start + SHARPE_STEP
        for ts, price, row in timeline:
            while next_sample < ts and next_sample <= self._market_end:
                equity_samples.append(equity)
                next_sample += SHARPE_STEP
            if row is None:
                quoted_mid = price
            else:
                fee = _to_float(row.get("fee"))
                position.apply(
                    buy=(row.get("side") or "").upper() == OrderSide.BUY.name,
                    qty=_to_float(row.get("qty")),
                    price=price,
                    fee=fee,
                )
                inventory_path.append((ts, position.inventory))
                fees_total += fee
                liquidity = (row.get("liquidity") or "").upper()
                if liquidity == "MAKER":
                    maker_fees += fee
                elif liquidity:
                    taker_fees += fee
            mark = price if quoted_mid is None else quoted_mid
            equity = position.cash + position.inventory * mark
            equity_max = max(equity_max, equity)
            drawdown = min(drawdown, equity - equity_max)
        while next_sample <= self._market_end:
            equity_samples.append(equity)
            next_sample += SHARPE_STEP

        bid, ask = _last_bbo(bbo_rows)
        mid_price = None
        if bid is not None and ask is not None:
            mid_price = (bid + ask) / 2.0
        elif bid is not None:
            mid_price = bid
        elif ask is not None:
            mid_price = ask

        bid_mark = bid if bid is not None else mid_price
        ask_mark = ask if ask is not None else mid_price

        inventory = position.inventory
        value_mid = inventory * mid_price if mid_price is not None else 0.0
        value_bidask = 0.0
        if inventory >= 0 and bid_mark is not None:
            value_bidask = inventory * bid_mark
        elif inventory < 0 and ask_mark is not None:
            value_bidask = inventory * ask_mark

        # Net and realised PnL both include fees_total, so unrealised PnL holds none.
        pnl_net_mid = position.cash + value_mid
        pnl_net_bidask = position.cash + value_bidask
        pnl_realized = position.realized

        inventory_mean, inventory_stdev = _time_weighted(
            inventory_path, self._market_start, self._market_end
        )
        inventory_max_abs = max((abs(value) for _, value in inventory_path), default=0.0)
        breaches = sum(1 for _, value in inventory_path if abs(value) > self.qmax)

        return {
            "pnl_realized": pnl_realized,
            "pnl_unrealized_mid": pnl_net_mid - pnl_realized,
            "pnl_unrealized_bidask": pnl_net_bidask - pnl_realized,
            "pnl_unrealized_marked": pnl_net_mid - pnl_realized,
            "fees_total": fees_total,
            "fees_maker": maker_fees,
            "fees_taker": taker_fees,
            "pnl_net_mid": pnl_net_mid,
            "pnl_net_bidask": pnl_net_bidask,
            "pnl_net": pnl_net_mid,
            "drawdown_max": drawdown,
            "sharpe_like": _sharpe_like(equity_samples),
            "inventory_mean": inventory_mean,
            "inventory_stdev": inventory_stdev,
            "inventory_max_abs": inventory_max_abs,
            "inventory_breaches": breaches,
        }

    def _latency_section(self, orders: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        place_latencies: list[float] = []
        cancel_latencies: list[float] = []
        for order in orders:
            ts_submit = order.get("ts_submit")
            ts_ack = order.get("ts_ack")
            ts_done = order.get("ts_done")
            status = (order.get("status") or "").upper()

            place_ms = _ms_delta(ts_submit, ts_ack)
            if place_ms is not None:
                place_latencies.append(place_ms)

            if status == "CANCELED":
                cancel_ms = _ms_delta(ts_ack, ts_done)
                if cancel_ms is not None:
                    cancel_latencies.append(cancel_ms)

        hazard_stats = self.runtime_stats.get("hazard", {}) or {}
        hazard_mode = hazard_stats.get("mode") or self.hazard_mode
        hazard_section = {
            "mode": hazard_mode,
            "rho_min": hazard_stats.get("rho_min"),
            "rho_max": hazard_stats.get("rho_max"),
            "rho_mean": hazard_stats.get("rho_mean"),
            "ttf_mae_ms_pred_vs_obs": hazard_stats.get("ttf_mae_ms_pred_vs_obs"),
            "fr_abs_error_pp_by_delta": hazard_stats.get("fr_abs_error_pp_by_delta"),
        }

        engine_dt_ms_mean = self.runtime_stats.get("engine_dt_ms_mean")
        if engine_dt_ms_mean is None:
            dt_samples = self.runtime_stats.get("engine_dt_ms_samples")
            if dt_samples:
                engine_dt_ms_mean = _safe_mean(dt_samples)

        events_processed = self.runtime_stats.get("events_processed")
        if events_processed is None:
            events_processed = self.runtime_stats.get("l2_events_count")

        return {
            "lat_place_ms_p50": _percentile(place_latencies, 50) if place_latencies else None,
            "lat_place_ms_p95": _percentile(place_latencies, 95) if place_latencies else None,
            "lat_cancel_ms_p50": _percentile(cancel_latencies, 50) if cancel_latencies else None,
            "lat_cancel_ms_p95": _percentile(cancel_latencies, 95) if cancel_latencies else None,
            "engine_dt_ms_mean": engine_dt_ms_mean,
            "events_processed": events_processed,
            "hazard": hazard_section,
        }

    def _params_section(self) -> dict[str, Any]:
        params_cfg = self.config.get("params", {})
        vol_state = self.runtime_stats.get("volatility", {})
        sigma_last = vol_state.get("sigma_last") or params_cfg.get("sigma")
        quote_cfg = self.config.get("quote", {})
        return {
            "gamma": params_cfg.get("gamma"),
            "tau": params_cfg.get("tau"),
            "spread_scale": params_cfg.get("spread_scale"),
            "sigma_ewma_last": sigma_last,
            "qmax": self.qmax,
            "ttl_ms": self.ttl_ms,
            "refresh_ms": self.refresh_ms,
            "min_spread_ticks": quote_cfg.get("min_spread_ticks", self.min_spread_ticks),
            "max_spread_ticks": quote_cfg.get("max_spread_ticks", self.max_spread_ticks),
        }

    def _quality_section(
        self,
        market: Mapping[str, Any],
        strategy: Mapping[str, Any],
        latency: Mapping[str, Any],
    ) -> dict[str, Any]:
        issues: list[str] = []
        status = "PASS"

        crossed = market.get("crossed_book_count") or 0
        if crossed:
            issues.append("crossed_book")
            status = "FAIL"

        maker_share = strategy.get("maker_share_pct")
        if maker_share is not None and maker_share < 50.0:
            issues.append("maker_share_lt_50")
            status = "FAIL"

        cancels_per_min = strategy.get("cancels_per_min") or 0.0
        kill_cfg = (
            self.config.get("risk", {}).get("kill_switch", {})
            if isinstance(self.config.get("risk"), Mapping)
            else {}
        )
        cancel_threshold = float(kill_cfg.get("max_cancels_per_min", 120.0))
        if cancels_per_min > cancel_threshold and status != "FAIL":
            issues.append("cancels_per_min_high")
            status = "WARN"

        resyncs = market.get("resync_count") or 0
        if resyncs and status != "FAIL":
            issues.append("book_resyncs")
            status = "WARN"

        return {
            "data_quality_ok": status != "FAIL",
            "issues": issues,
            "status": status,
        }

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------
    def _export_csv(self, path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        keys = sorted(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(_stringify(row))

    def _export_order_sample(self, path: Path, orders: Sequence[Mapping[str, Any]]) -> None:
        if not orders:
            return
        sample_size = max(1, int(len(orders) * 0.01))
        step = max(len(orders) // sample_size, 1)
        sample = orders[::step]
        self._export_csv(path, sample)

    def _format_console_summary(self, summary: Mapping[str, Any]) -> list[str]:
        meta = summary["meta"]
        pnl = summary["pnl"]
        strategy = summary["strategy"]
        market = summary["market"]
        latency = summary["latency_engine_hazard"]
        params = summary["params"]
        quality = summary["quality"]

        lines = []
        lines.append(
            "Session {symbol} ({mode}) {start} → {end}  |  id={run_id}".format(
                symbol=meta["symbol"],
                mode=meta["mode"],
                start=meta["started_at"].split("T")[1][:8] if meta.get("started_at") else "?",
                end=meta["ended_at"].split("T")[1][:8] if meta.get("ended_at") else "?",
                run_id=self.run_uuid[:8],
            )
        )
        lines.append(
            "PnL(net) {net:+.2f}   Real:{real:+.2f}  Unrl:{unrl:+.2f}  Fees:{fees:.2f}   DDmax:{dd:.2f}".format(
                net=pnl.get("pnl_net_mid", pnl.get("pnl_net", 0.0)),
                real=pnl.get("pnl_realized", 0.0),
                unrl=pnl.get("pnl_unrealized_mid", pnl.get("pnl_unrealized_marked", 0.0)),
                fees=pnl.get("fees_total", 0.0),
                dd=pnl.get("drawdown_max", 0.0),
            )
        )
        lines.append(
            "Inventory  mean:{mean:.4f}  stdev:{stdev:.4f}  max|q|:{max_abs:.4f}  breaches:{breaches}".format(
                mean=pnl.get("inventory_mean", 0.0) or 0.0,
                stdev=pnl.get("inventory_stdev", 0.0) or 0.0,
                max_abs=pnl.get("inventory_max_abs", 0.0) or 0.0,
                breaches=pnl.get("inventory_breaches", 0) or 0,
            )
        )
        lines.append(
            "Fills      n={n}  maker%:{maker:.1f}  maker_vwap:{maker_vwap:.2f}  taker_vwap:{taker_vwap:.2f}".format(
                n=strategy.get("fills_count", 0),
                maker=strategy.get("maker_share_pct", 0.0) or 0.0,
                maker_vwap=strategy.get("maker_vwap", 0.0) or 0.0,
                taker_vwap=strategy.get("taker_vwap", 0.0) or 0.0,
            )
        )
        lines.append(
            "Quotes     orders:{orders}  rejected:{rejected}  cancels/min:{cpm:.1f}  replace_efficiency:{eff}%".format(
                orders=strategy.get("orders_submitted", 0),
                rejected=strategy.get("orders_rejected", 0),
                cpm=strategy.get("cancels_per_min", 0.0) or 0.0,
                eff=round(strategy.get("replace_efficiency_pct", 0.0) or 0.0, 1),
            )
        )
        lines.append(
            "Market     spread[p50/p95]: {p50:.2f} / {p95:.2f} ticks   sigma_ewma:{sigma:.5f}".format(
                p50=market.get("spread_ticks_p50", 0.0) or 0.0,
                p95=market.get("spread_ticks_p95", 0.0) or 0.0,
                sigma=market.get("mid_sigma_ewma", 0.0) or 0.0,
            )
        )
        hazard = latency.get("hazard", {}) if latency else {}
        hazard_line = "Hazard     mode:{mode}  ttf_MAE:{mae} ms".format(
            mode=hazard.get("mode") or "n/a",
            mae=round(hazard.get("ttf_mae_ms_pred_vs_obs") or 0.0, 2),
        )
        fr_errors = hazard.get("fr_abs_error_pp_by_delta")
        if isinstance(fr_errors, Mapping) and fr_errors:
            first_delta = next(iter(sorted(fr_errors)))
            hazard_line += "  FR|δ={delta} err:{err:.2f} pp".format(
                delta=first_delta,
                err=fr_errors[first_delta],
            )
        lines.append(hazard_line)
        lines.append(
            "Params     γ={gamma}  τ={tau}s  s={scale}  qmax={qmax}  ttl={ttl}ms".format(
                gamma=params.get("gamma"),
                tau=params.get("tau"),
                scale=params.get("spread_scale"),
                qmax=params.get("qmax"),
                ttl=params.get("ttl_ms"),
            )
        )
        lines.append(
            "Status     {status}  issues={issues}".format(
                status=quality.get("status"),
                issues=",".join(quality.get("issues", [])) or "none",
            )
        )
        saved_path = summary["meta"].get("summary_path")
        if saved_path:
            path_obj = Path(saved_path)
            try:
                display_path = str(path_obj.relative_to(Path.cwd()))
            except ValueError:
                display_path = str(path_obj)
            lines.append(f"Saved      {display_path}")
        return lines


__all__ = ["KPIAggregator", "KPISummary"]
