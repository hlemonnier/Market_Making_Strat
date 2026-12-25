"""What was known at any instant about a contract and its more traded sister contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from research.fill_edge.data import DAY_MS, MarketDay

SLOW_STEP_MS = 100
PUBLISHED_WINDOWS_MS = (1_000, 3_000, 10_000)
FAST_WINDOWS_MS = (20, 50, 200, 500)
WINDOWS_MS = PUBLISHED_WINDOWS_MS + FAST_WINDOWS_MS
# Typical trade of each contract, to scale trade sizes.
TRADE_SCALE = {
    "BTCUSDC": 0.015,
    "BTCUSDT": 0.02,
    "ETHUSDC": 0.3,
    "ETHUSDT": 0.3,
    "SOLUSDC": 5.0,
    "SOLUSDT": 5.0,
}


@njit(cache=True)
def _count_until(times: np.ndarray, when: np.ndarray) -> np.ndarray:
    """How many of the sorted ``times`` are at or before each of the sorted ``when``."""

    counts = np.empty(len(when), np.int64)
    j = 0
    for i in range(len(when)):
        while j < len(times) and times[j] <= when[i]:
            j += 1
        counts[i] = j
    return counts


@njit(cache=True)
def _decayed_sum(times: np.ndarray, marks: np.ndarray, when: np.ndarray, tau: float) -> np.ndarray:
    total = np.empty(len(when))
    state = last = 0.0
    j = np.searchsorted(times, when[0] - 30 * tau)  # older events weigh less than 1e-13
    for i in range(len(when)):
        while j < len(times) and times[j] <= when[i]:
            state = state * np.exp(-(times[j] - last) / tau) + marks[j]
            last = times[j]
            j += 1
        total[i] = state * np.exp(-(when[i] - last) / tau)
    return total


@njit(cache=True)
def _ema(values: np.ndarray, weight: float) -> np.ndarray:
    smooth = np.empty(len(values))
    state = values[0]
    for i in range(len(values)):
        state += weight * (values[i] - state)
        smooth[i] = state
    return smooth


@njit(cache=True)
def _shown_since(times: np.ndarray, price: np.ndarray) -> np.ndarray:
    since = np.empty(len(times), np.int64)
    start = times[0]
    for i in range(len(times)):
        if i > 0 and price[i] != price[i - 1]:
            start = times[i]
        since[i] = start
    return since


@dataclass(slots=True)
class Block:
    """Features of many instants. A sell sees ``signed`` negated and ``bid`` and ``ask`` swapped."""

    signed: np.ndarray
    common: np.ndarray
    bid: np.ndarray
    ask: np.ndarray

    def seen_from(self, side: int) -> np.ndarray:
        own, opposite = (self.bid, self.ask) if side > 0 else (self.ask, self.bid)
        return np.column_stack([side * self.signed, self.common, own, opposite])


class _Contract:
    """Running sums of one contract over a day."""

    def __init__(self, day: MarketDay, scale: float) -> None:
        self.day = day
        bid, ask = day.bid, day.ask
        self.mid = 0.5 * (bid.astype(np.float64) + ask)
        bought, sold = np.zeros(len(bid)), np.zeros(len(bid))
        bought[1:] = np.where(bid[1:] >= bid[:-1], day.bid_size[1:], 0.0)
        bought[1:] -= np.where(bid[1:] <= bid[:-1], day.bid_size[:-1], 0.0)
        sold[1:] = np.where(ask[1:] <= ask[:-1], day.ask_size[1:], 0.0)
        sold[1:] -= np.where(ask[1:] >= ask[:-1], day.ask_size[:-1], 0.0)
        self.flow = np.append(0.0, np.cumsum(bought - sold))
        self.flow_size = np.append(0.0, np.cumsum(np.abs(bought) + np.abs(sold)))
        self.net_volume = np.append(0.0, np.cumsum(day.side * day.size))
        self.volume = np.append(0.0, np.cumsum(day.size))
        self.mark = np.log1p(day.size / scale)
        self.bid_since = _shown_since(day.quote_ms, bid)
        self.ask_since = _shown_since(day.quote_ms, ask)

    def at(self, when: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return the signed features and the other state variables at each instant."""

        day = self.day
        quotes, trades = _count_until(day.quote_ms, when), _count_until(day.trade_ms, when)
        i = np.maximum(quotes - 1, 0)
        mid, bid, ask = self.mid[i], day.bid[i], day.ask[i]
        bid_size, ask_size = day.bid_size[i], day.ask_size[i]
        both = np.maximum(bid_size + ask_size, 1e-12)
        micro = (bid * ask_size + ask * bid_size) / both
        signed = {
            "imbalance": (bid_size - ask_size) / both,
            "microprice": np.clip(1e4 * (micro - mid) / mid, -5, 5),
        }
        for window in WINDOWS_MS:
            quotes_then = _count_until(day.quote_ms, when - window)
            trades_then = _count_until(day.trade_ms, when - window)
            flow = self.flow[quotes] - self.flow[quotes_then]
            flow_size = self.flow_size[quotes] - self.flow_size[quotes_then]
            net = self.net_volume[trades] - self.net_volume[trades_then]
            volume = self.volume[trades] - self.volume[trades_then]
            move = 1e4 * (mid - self.mid[np.maximum(quotes_then - 1, 0)]) / mid
            signed[f"order_flow_{window}"] = np.where(
                flow_size > 1e-12, flow / np.maximum(flow_size, 1e-12), 0.0
            )
            signed[f"trade_flow_{window}"] = np.where(
                volume > 1e-9, net / np.maximum(volume, 1e-9), 0.0
            )
            signed[f"return_{window}"] = np.where(quotes_then > 0, np.clip(move, -40, 40), 0.0)
        state = {}
        for tau in (1_000, 5_000):
            buys = _decayed_sum(
                day.trade_ms, np.where(day.side > 0, self.mark, 0.0), when, float(tau)
            )
            sells = _decayed_sum(
                day.trade_ms, np.where(day.side < 0, self.mark, 0.0), when, float(tau)
            )
            signed[f"hawkes_{tau}"] = (buys - sells) / (buys + sells + 1.0)
            state[f"burst_{tau}"] = np.log1p(buys + sells)
        state["mid"] = mid
        state["spread"] = 1e4 * (ask - bid) / mid
        state["bid_size"] = np.log1p(bid_size * mid * day.tick)
        state["ask_size"] = np.log1p(ask_size * mid * day.tick)
        state["bid_age"] = np.log1p(np.maximum(when - self.bid_since[i], 0))
        state["ask_age"] = np.log1p(np.maximum(when - self.ask_since[i], 0))
        return signed, state


class Features:
    """Features of a day at any sorted instants. They use only events at or before each instant."""

    def __init__(self, own: MarketDay, sister: MarketDay, own_scale: float, sister_scale: float):
        self.own, self.sister = _Contract(own, own_scale), _Contract(sister, sister_scale)
        self.unit = np.log(sister.tick / own.tick)
        self.start_ms = int(max(own.quote_ms[0], sister.quote_ms[0]))
        # Slow states, refreshed every 100 ms: usual gap between the contracts, volatility.
        grid = np.arange(SLOW_STEP_MS, DAY_MS, SLOW_STEP_MS, dtype=np.int64)
        log_mid = np.log(day_mid(self.own, grid))
        gap = 1e4 * (np.log(day_mid(self.sister, grid)) - log_mid + self.unit)
        first = min(int(np.searchsorted(grid, self.start_ms)), len(grid) - 1)
        gap[:first] = gap[first]
        second = 1_000 // SLOW_STEP_MS
        move = np.zeros(len(grid))
        move[second:] = 1e4 * (log_mid[second:] - log_mid[:-second])
        self.usual_gap = {s: _ema(gap, _half_life(s)) for s in (5, 60, 600)}
        self.volatility = {s: np.sqrt(_ema(move**2, _half_life(s))) for s in (30, 300)}
        self.names: list[str] = []

    def at(self, when: np.ndarray) -> Block:
        own, own_state = self.own.at(when)
        sister, sister_state = self.sister.at(when)
        slow = np.clip(when // SLOW_STEP_MS - 1, 0, DAY_MS // SLOW_STEP_MS - 2)
        signed = {f"own_{name}": values for name, values in own.items()}
        signed |= {f"sister_{name}": values for name, values in sister.items()}
        gap = 1e4 * (np.log(sister_state["mid"]) - np.log(own_state["mid"]) + self.unit)
        for seconds, usual in self.usual_gap.items():
            signed[f"gap_{seconds}s"] = np.clip(gap - usual[slow], -20, 20)
        common = {f"volatility_{s}s": values[slow] for s, values in self.volatility.items()}
        for name in ("spread", "burst_1000", "burst_5000"):
            common[f"own_{name}"] = own_state[name]
        for name in ("burst_1000", "burst_5000", "spread"):
            common[f"sister_{name}"] = sister_state[name]
        paired = [
            (f"{contract}_{name}", state[f"bid_{name}"], state[f"ask_{name}"])
            for contract, state in (("own", own_state), ("sister", sister_state))
            for name in ("size", "age")
        ]
        self.names = [
            *signed,
            *common,
            *(f"{name}_same_side" for name, _, _ in paired),
            *(f"{name}_other_side" for name, _, _ in paired),
        ]
        return Block(
            signed=np.column_stack(list(signed.values())).astype(np.float32),
            common=np.column_stack(list(common.values())).astype(np.float32),
            bid=np.column_stack([bid for _, bid, _ in paired]).astype(np.float32),
            ask=np.column_stack([ask for _, _, ask in paired]).astype(np.float32),
        )


def day_mid(contract: _Contract, when: np.ndarray) -> np.ndarray:
    return contract.mid[np.maximum(_count_until(contract.day.quote_ms, when) - 1, 0)]


def _half_life(seconds: float) -> float:
    return float(1 - 0.5 ** (SLOW_STEP_MS / 1_000 / seconds))


def is_published(name: str) -> bool:
    """Whether M5 of the-cost-of-learning-to-trade already had this feature."""

    if name.startswith(("gap_", "sister_microprice", "sister_hawkes_5000")) or "_age" in name:
        return False
    if name.startswith(("sister_burst", "sister_spread", "sister_size")):
        return False
    return not name.endswith(tuple(f"_{window}" for window in FAST_WINDOWS_MS))
