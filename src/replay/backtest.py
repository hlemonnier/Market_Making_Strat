"""Run the strategy on best quotes and trades, and measure what its fills were worth."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from core.clock import ReplayClock
from core.config import Settings
from core.eventbus import EventBus
from core.types import Fill, Order, OrderSide, OrderStatus
from data.binance.archive import ArchiveRepository
from replay.replayer import MarketDataReplayer
from simulator.l1_engine import L1Engine
from simulator.rules import PaperRules

MARKOUT_SECONDS = (1, 5, 30)
BLOCK_SECONDS = 600


@dataclass
class Backtest:
    """Fills and orders of one replayed window, with the quotes they are judged against."""

    quotes: pl.DataFrame
    fills: list[Fill] = field(default_factory=list)
    orders: dict[str, Order] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return the PnL marked at mid, and markouts in bps of the price, net of fees."""

        times = self.quotes["ts"].dt.epoch("us").to_numpy()
        mids = ((self.quotes["bid"] + self.quotes["ask"]) / 2).to_numpy()
        seconds = (times[-1] - times[0]) / 1e6
        ts = np.array([_micros(fill.ts_event) for fill in self.fills], dtype=np.int64)
        side = np.array([1.0 if f.side is OrderSide.BUY else -1.0 for f in self.fills])
        price = np.array([fill.price for fill in self.fills])
        quantity = np.array([fill.quantity for fill in self.fills])
        fee = np.array([fill.fee for fill in self.fills])

        cash = -side * price * quantity - fee
        inventory = np.cumsum(side * quantity)
        equity = _equity(times, mids, ts, cash, side * quantity)
        notional = float(np.sum(price * quantity))
        result: dict[str, Any] = {
            "hours": seconds / 3600,
            "fills": len(self.fills),
            "orders": len(self.orders),
            "rejected": sum(o.status is OrderStatus.REJECTED for o in self.orders.values()),
            "notional": notional,
            "maker_share": _share(f.liquidity == "maker" for f in self.fills),
            "pnl_net": float(equity[-1]),
            "pnl_net_bps": float(equity[-1]) / notional * 1e4 if notional else None,
            "fees": float(np.sum(fee)),
            "drawdown_max": float(np.min(equity - np.maximum.accumulate(np.maximum(equity, 0)))),
            "inventory_max_abs": float(np.max(np.abs(inventory))) if len(inventory) else 0.0,
            "quoted_share": self._quoted_share(times[0], times[-1]),
        }
        # Average over the notional, so that small partial fills weigh little.
        weight = price * quantity
        fee_bps = fee / weight * 1e4 if len(weight) else fee
        for horizon in MARKOUT_SECONDS:
            markout = side * (_at(times, mids, ts + horizon * 1_000_000) - price) / price * 1e4
            result[f"markout_{horizon}s_bps"] = (
                float(np.average(markout - fee_bps, weights=weight)) if notional else None
            )
        edges = np.arange(times[0], times[-1] + 1, BLOCK_SECONDS * 1_000_000)
        result["pnl_blocks"] = np.diff(np.append(_at(times, equity, edges), equity[-1])).tolist()
        return result

    def _quoted_share(self, start: int, end: int) -> float:
        """Return the share of time with an order in the book, averaged over both sides."""

        resting = 0
        for order in self.orders.values():
            if order.ts_ack is None or order.status is OrderStatus.REJECTED:
                continue
            done = min(_micros(order.ts_done), end) if order.ts_done else end
            resting += max(done - _micros(order.ts_ack), 0)
        return resting / 2 / max(end - start, 1)


async def run_backtest(
    *,
    settings: Settings,
    rules: PaperRules,
    strategy_config: Mapping[str, Any],
    quotes: pl.DataFrame,
    trades: pl.DataFrame,
) -> Backtest:
    if quotes.is_empty():
        raise ValueError("The archive has no quotes in this window")
    controller_module = importlib.import_module("strategy.as.controller")
    bus: EventBus[Any] = EventBus()
    clock = ReplayClock()
    engine = L1Engine(settings=settings, bus=bus, rules=rules, symbol=settings.symbol, clock=clock)
    controller = controller_module.AvellanedaStoikovV1(
        settings=settings,
        rules=rules,
        bus=bus,
        repo=None,
        config=dict(strategy_config),
        clock=clock,
    )
    result = Backtest(quotes=quotes)

    async def on_fill(fill: Fill) -> None:
        result.fills.append(fill)

    async def on_order(order: Order) -> None:
        result.orders[order.order_id] = order

    bus.subscribe("fills", on_fill)
    bus.subscribe("orders_in", on_order)
    replayer = MarketDataReplayer(
        settings=settings,
        repo=ArchiveRepository(quotes=quotes, trades=trades),
        bus=bus,
        config=settings.app.model_copy(
            update={
                "symbols": [settings.symbol],
                "deterministic": True,
                "replay_from": None,
                "replay_to": None,
            }
        ),
        register_run=False,
        clock=clock,
    )
    await engine.run()
    await controller.run()
    await replayer.run()
    return result


def block_interval(
    blocks: Sequence[float], *, samples: int = 2_000, seed: int = 0
) -> tuple[float, float]:
    """Return a 95% bootstrap interval for the sum of independent blocks."""

    values = np.asarray(blocks)
    rng = np.random.default_rng(seed)
    sums = values[rng.integers(0, len(values), size=(samples, len(values)))].sum(axis=1)
    low, high = np.percentile(sums, [2.5, 97.5])
    return float(low), float(high)


def _micros(ts: datetime) -> int:
    return round(ts.timestamp() * 1e6)


def _at(times: np.ndarray, values: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Return the last value known at each time."""

    index = np.searchsorted(times, when, side="right") - 1
    return values[np.clip(index, 0, len(values) - 1)]


def _equity(
    times: np.ndarray, mids: np.ndarray, ts: np.ndarray, cash: np.ndarray, signed: np.ndarray
) -> np.ndarray:
    """Return cash plus inventory at mid after every quote."""

    done = np.searchsorted(ts, times, side="right")
    cash_path = np.append(0.0, np.cumsum(cash))
    inventory_path = np.append(0.0, np.cumsum(signed))
    # Fills after the last quote count too.
    done[-1] = len(ts)
    return cash_path[done] + inventory_path[done] * mids


def _share(flags: Any) -> float | None:
    values = list(flags)
    return sum(values) / len(values) if values else None


__all__ = ["Backtest", "BLOCK_SECONDS", "MARKOUT_SECONDS", "block_interval", "run_backtest"]
