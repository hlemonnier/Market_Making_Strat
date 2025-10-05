"""Utilities to render HTML KPI reports from run artefacts."""
from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping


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


def _build_timeseries(fills: Iterable[Mapping[str, object]]) -> dict[str, list]:
    entries: list[tuple[datetime, float, float, float]] = []
    cash = 0.0
    inventory = 0.0
    for row in sorted(fills, key=lambda item: item.get("ts")):
        ts_dt = _parse_ts(row.get("ts"))
        if ts_dt is None:
            continue
        qty = float(row.get("qty", 0.0))
        price = float(row.get("px", 0.0))
        fee = float(row.get("fee", 0.0))
        side = (row.get("side") or "").upper()
        if side == "BUY":
            cash -= price * qty
            inventory += qty
        else:
            cash += price * qty
            inventory -= qty
        cash -= fee
        equity = cash + inventory * price
        entries.append((ts_dt, cash, inventory, equity))
    return {
        "timestamps": [_iso(ts) for ts, *_ in entries],
        "realized": [round(cash, 6) for _, cash, _, _ in entries],
        "inventory": [round(inv, 6) for _, _, inv, _ in entries],
        "equity": [round(eq, 6) for _, _, _, eq in entries],
    }


def _build_ttf_samples(exposures: Iterable[Mapping[str, object]]) -> list[float]:
    samples: list[float] = []
    for row in exposures:
        fills_cnt = int(row.get("fills_cnt", 0))
        if fills_cnt <= 0:
            continue
        time_exposed = row.get("time_exposed")
        try:
            samples.append(float(time_exposed))
        except (TypeError, ValueError):
            continue
    return samples


def render_html_report(
    *,
    summary: Mapping[str, object],
    fills: Iterable[Mapping[str, object]],
    exposures: Iterable[Mapping[str, object]],
    output_path: Path,
) -> None:
    timeseries = _build_timeseries(fills)
    ttf_samples = _build_ttf_samples(exposures)
    strategy = summary.get("strategy", {}) if isinstance(summary.get("strategy"), Mapping) else {}
    pnl_section = summary.get("pnl", {}) if isinstance(summary.get("pnl"), Mapping) else {}
    market = summary.get("market", {}) if isinstance(summary.get("market"), Mapping) else {}
    latency = summary.get("latency_engine_hazard", {}) if isinstance(summary.get("latency_engine_hazard"), Mapping) else {}
    hazard = latency.get("hazard", {}) if isinstance(latency.get("hazard"), Mapping) else {}

    fill_ratio_by_delta = strategy.get("fill_ratio_by_delta", {}) if isinstance(strategy.get("fill_ratio_by_delta"), Mapping) else {}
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
          <tr><th>Cancels/min</th><td>{round(strategy.get('cancels_per_min') or 0, 2)}</td></tr>
          <tr><th>Replace efficiency %</th><td>{round(strategy.get('replace_efficiency_pct') or 0, 2)}</td></tr>
        </table>
      </div>
      <div class=\"card\">
        <h2>PnL</h2>
        <table>
          <tr><th>Net (mid)</th><td>{round(pnl_section.get('pnl_net_mid') or 0, 4)}</td></tr>
          <tr><th>Net (bid/ask)</th><td>{round(pnl_section.get('pnl_net_bidask') or 0, 4)}</td></tr>
          <tr><th>Realized</th><td>{round(pnl_section.get('pnl_realized') or 0, 4)}</td></tr>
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
          <tr><th>FR deltas</th><td>{', '.join(sorted(hazard.get('fr_abs_error_pp_by_delta', {{}}).keys()))}</td></tr>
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
        <h2>Realized PnL & Equity</h2>
        <canvas id=\"chartPnl\" height=\"200\"></canvas>
      </div>
      <div class=\"card\">
        <h2>Inventory</h2>
        <canvas id=\"chartInventory\" height=\"200\"></canvas>
      </div>
      <div class=\"card\">
        <h2>TTF Histogram</h2>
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
