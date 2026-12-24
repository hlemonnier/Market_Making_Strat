"""Utilities to render HTML KPI reports from run artefacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _iso(ts: datetime | str | None) -> str | None:
    if ts is None:
        return None
    if isinstance(ts, str):
        return ts
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return ts.astimezone(datetime.now().astimezone().tzinfo).isoformat()


def _parse_ts(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


@dataclass(slots=True)
class AverageCostPosition:
    """Cash, position and realised PnL of a sequence of fills.

    ``realized`` is the profit of closed quantity against its average entry price, less every
    fee paid so far, including those of a position that is still open. Net PnL is
    ``cash + inventory * mark``, and what it has beyond ``realized`` is unrealised.
    """

    cash: float = 0.0
    inventory: float = 0.0
    average_cost: float = 0.0
    realized: float = 0.0

    def apply(self, *, buy: bool, qty: float, price: float, fee: float) -> None:
        change = qty if buy else -qty
        before = self.inventory
        self.cash -= price * change
        self.cash -= fee
        self.inventory += change
        self.realized -= fee
        if before * change >= 0:
            if self.inventory:
                entry = before * self.average_cost + change * price
                self.average_cost = entry / self.inventory
            return
        closed = min(abs(before), qty)
        gain = price - self.average_cost
        self.realized += closed * (gain if before > 0 else -gain)
        if qty > closed:
            self.average_cost = price


def _build_timeseries(fills: Iterable[Mapping[str, Any]]) -> dict[str, list]:
    entries: list[tuple[datetime, float, float, float]] = []
    position = AverageCostPosition()
    dated = [(ts, row) for row in fills if (ts := _parse_ts(row.get("ts"))) is not None]
    for ts_dt, row in sorted(dated, key=lambda pair: pair[0].timestamp()):
        price = float(row.get("px", 0.0))
        position.apply(
            buy=(row.get("side") or "").upper() == "BUY",
            qty=float(row.get("qty", 0.0)),
            price=price,
            fee=float(row.get("fee", 0.0)),
        )
        equity = position.cash + position.inventory * price
        entries.append((ts_dt, position.realized, position.inventory, equity))
    return {
        "timestamps": [_iso(ts) for ts, *_ in entries],
        "realized": [round(realized, 6) for _, realized, _, _ in entries],
        "inventory": [round(inv, 6) for _, _, inv, _ in entries],
        "equity": [round(eq, 6) for _, _, _, eq in entries],
    }


def _build_ttf_samples(
    orders: Iterable[Mapping[str, Any]], fills: Iterable[Mapping[str, Any]]
) -> list[float]:
    """Return the seconds from submission to first fill of each filled order."""

    submitted = {str(row.get("id")): _parse_ts(row.get("ts_submit")) for row in orders}
    waits: dict[str, float] = {}
    for row in fills:
        order_id = str(row.get("order_id"))
        start, end = submitted.get(order_id), _parse_ts(row.get("ts"))
        if start is None or end is None:
            continue
        wait = max(end.timestamp() - start.timestamp(), 0.0)
        waits[order_id] = min(wait, waits.get(order_id, wait))
    return [round(wait, 6) for wait in waits.values()]


def _section(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def render_html_report(
    *,
    summary: Mapping[str, Any],
    orders: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    timeseries = _build_timeseries(fills)
    ttf_samples = _build_ttf_samples(orders, fills)
    strategy = _section(summary.get("strategy"))
    pnl_section = _section(summary.get("pnl"))
    market = _section(summary.get("market"))
    latency = _section(summary.get("latency_engine_hazard"))
    hazard = _section(latency.get("hazard"))
    fr_errors = _section(hazard.get("fr_abs_error_pp_by_delta"))
    fill_ratio_by_delta = _section(strategy.get("fill_ratio_by_delta"))
    fr_labels = list(fill_ratio_by_delta.keys())
    fr_values = [fill_ratio_by_delta[label] for label in fr_labels]

    html = f"""<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <title>KPI Report - {summary.get('run_id')}</title>
    <script src=\"https://cdn.jsdelivr.net/npm/chart.js\"></script>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 1.5rem; background-color: #fafafa; }}
      h1 {{ margin-bottom: 0.2rem; }}
      .meta {{ color: #555; margin-bottom: 1.5rem; }}
      .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }}
      .card {{ background: #fff; border-radius: 8px; padding: 1rem 1.25rem; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
      table {{ width: 100%; border-collapse: collapse; }}
      th, td {{ text-align: left; padding: 0.25rem 0; }}
      th {{ font-weight: 600; color: #444; }}
      .status-Fail {{ color: #c0392b; font-weight: 700; }}
      .status-Pass {{ color: #27ae60; font-weight: 700; }}
      canvas {{ background: #fff; }}
    </style>
  </head>
  <body>
    <h1>Run KPI Report</h1>
    <div class=\"meta\">
      <strong>Run ID:</strong> {summary.get('run_id')}<br/>
      <strong>Symbol:</strong> {summary.get('meta', {}).get('symbol')} ({summary.get('meta', {}).get('mode')})<br/>
      <strong>Window:</strong> {summary.get('meta', {}).get('started_at')} → {summary.get('meta', {}).get('ended_at')} ({round(summary.get('meta', {}).get('duration_s', 0), 1)}s)
    </div>

    <div class=\"grid\">
      <div class=\"card\">
        <h2>Strategy</h2>
        <table>
          <tr><th>Fills</th><td>{strategy.get('fills_count')}</td></tr>
          <tr><th>Maker %</th><td>{round(strategy.get('maker_share_pct') or 0, 2)}</td></tr>
          <tr><th>Orders</th><td>{strategy.get('orders_submitted')}</td></tr>
          <tr><th>Rejected</th><td>{strategy.get('orders_rejected')}</td></tr>
          <tr><th>Cancels/min</th><td>{round(strategy.get('cancels_per_min') or 0, 2)}</td></tr>
          <tr><th>Replace efficiency %</th><td>{round(strategy.get('replace_efficiency_pct') or 0, 2)}</td></tr>
        </table>
      </div>
      <div class=\"card\">
        <h2>PnL</h2>
        <table>
          <tr><th>Net (mid)</th><td>{round(pnl_section.get('pnl_net_mid') or 0, 4)}</td></tr>
          <tr><th>Net (bid/ask)</th><td>{round(pnl_section.get('pnl_net_bidask') or 0, 4)}</td></tr>
          <tr><th>Realized (after fees)</th><td>{round(pnl_section.get('pnl_realized') or 0, 4)}</td></tr>
          <tr><th>Unrealized (mid)</th><td>{round(pnl_section.get('pnl_unrealized_mid') or 0, 4)}</td></tr>
          <tr><th>Unrealized (bid/ask)</th><td>{round(pnl_section.get('pnl_unrealized_bidask') or 0, 4)}</td></tr>
          <tr><th>Fees</th><td>{round(pnl_section.get('fees_total') or 0, 4)}</td></tr>
          <tr><th>Drawdown max</th><td>{round(pnl_section.get('drawdown_max') or 0, 4)}</td></tr>
        </table>
      </div>
      <div class=\"card\">
        <h2>Market</h2>
        <table>
          <tr><th>Spread p50</th><td>{round(market.get('spread_ticks_p50') or 0, 3)}</td></tr>
          <tr><th>Spread p95</th><td>{round(market.get('spread_ticks_p95') or 0, 3)}</td></tr>
          <tr><th>σ EWMA</th><td>{market.get('mid_sigma_ewma')}</td></tr>
          <tr><th>OFI mean</th><td>{round(market.get('ofi_mean') or 0, 6)}</td></tr>
          <tr><th>Imbalance mean</th><td>{round(market.get('imbalance_mean') or 0, 4)}</td></tr>
        </table>
      </div>
      <div class=\"card\">
        <h2>Hazard</h2>
        <table>
          <tr><th>Mode</th><td>{hazard.get('mode')}</td></tr>
          <tr><th>ρ mean</th><td>{hazard.get('rho_mean')}</td></tr>
          <tr><th>TTF MAE (ms)</th><td>{round(hazard.get('ttf_mae_ms_pred_vs_obs') or 0, 2)}</td></tr>
          <tr><th>ρ min/max</th><td>{hazard.get('rho_min')} / {hazard.get('rho_max')}</td></tr>
          <tr><th>FR deltas</th><td>{', '.join(sorted(fr_errors))}</td></tr>
        </table>
      </div>
      <div class=\"card\">
        <h2>Status</h2>
        <p class=\"status-{summary.get('quality', {}).get('status', '').capitalize()}\">{summary.get('quality', {}).get('status')}</p>
        <p><strong>Issues:</strong> {', '.join(summary.get('quality', {}).get('issues', [])) or 'None'}</p>
      </div>
    </div>

    <div class=\"grid\">
      <div class=\"card\">
        <h2>Realized PnL (after fees) & Equity</h2>
        <canvas id=\"chartPnl\" height=\"200\"></canvas>
      </div>
      <div class=\"card\">
        <h2>Inventory</h2>
        <canvas id=\"chartInventory\" height=\"200\"></canvas>
      </div>
      <div class=\"card\">
        <h2>Time to First Fill by Order</h2>
        <canvas id=\"chartTtf\" height=\"200\"></canvas>
      </div>
      <div class=\"card\">
        <h2>Fill Ratio by δ</h2>
        <canvas id=\"chartFillRatio\" height=\"200\"></canvas>
      </div>
    </div>

    <script>
      const pnlData = {json.dumps(timeseries)};
      const ttfSamples = {json.dumps(ttf_samples)};
      const fillRatioLabels = {json.dumps(fr_labels)};
      const fillRatioValues = {json.dumps(fr_values)};

      if (pnlData.timestamps.length) {{
        new Chart(document.getElementById('chartPnl'), {{
          type: 'line',
          data: {{
            labels: pnlData.timestamps,
            datasets: [
              {{ label: 'Realized PnL', data: pnlData.realized, borderColor: '#2980b9', tension: 0.2, fill: false }},
              {{ label: 'Equity', data: pnlData.equity, borderColor: '#27ae60', tension: 0.2, fill: false, borderDash: [6,3] }}
            ]
          }},
          options: {{ scales: {{ x: {{ display: true }}, y: {{ display: true }} }} }}
        }});
        new Chart(document.getElementById('chartInventory'), {{
          type: 'line',
          data: {{ labels: pnlData.timestamps, datasets: [{{ label: 'Inventory', data: pnlData.inventory, borderColor: '#8e44ad', tension: 0.2, fill: false }}] }},
          options: {{ scales: {{ x: {{ display: true }}, y: {{ display: true }} }} }}
        }});
      }}

      new Chart(document.getElementById('chartTtf'), {{
        type: 'bar',
        data: {{
          labels: ttfSamples.map((_, idx) => idx + 1),
          datasets: [{{ label: 'TTF (s)', data: ttfSamples, backgroundColor: '#f39c12' }}]
        }},
        options: {{ scales: {{ x: {{ display: false }}, y: {{ beginAtZero: true }} }} }}
      }});

      new Chart(document.getElementById('chartFillRatio'), {{
        type: 'bar',
        data: {{ labels: fillRatioLabels, datasets: [{{ label: 'Fill ratio', data: fillRatioValues, backgroundColor: '#16a085' }}] }},
        options: {{ scales: {{ y: {{ beginAtZero: true }} }} }}
      }});
    </script>
  </body>
</html>
"""

    output_path.write_text(html, encoding="utf-8")
