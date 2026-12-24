"""Probabilistic hazard-based queue model for passive orders."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Sequence

from calibration.hazard_fit import HazardFitResult
from core.types import Order, OrderSide
from simulator.book import OrderBook

_EPS = 1e-12


@dataclass(slots=True)
class HazardFillEvent:
    order_id: str
    order: Order
    price: float
    quantity: float
    ts_event: datetime


@dataclass(slots=True)
class HazardCancelEvent:
    order_id: str
    order: Order
    reason: str
    ts_event: datetime


@dataclass(slots=True)
class _HazardState:
    order: Order
    queue_ahead: float
    qty_remaining: float
    rng: random.Random
    created_at: datetime
    expiry: datetime | None
    queue_initial: float
    delta_ticks: int | None = None
    predicted_ttf_ms: float | None = None
    predicted_fill_prob: float | None = None
    prediction_recorded: bool = False
    ttf_recorded: bool = False
    outcome_recorded: bool = False


@dataclass(slots=True)
class HazardCoefficients:
    alpha_mo: float
    k: float
    beta_spread: float
    beta_ofi: float
    beta_imbalance: float
    beta_depth_lvl: float
    beta_sigma: float
    beta_tod: float
    alpha_cancel: float
    gamma_depth_lvl: float
    gamma_depth_side: float
    gamma_sigma: float
    gamma_tod: float


class HazardQueueModel:
    """Hazard-rate queue depletion model without L3 data."""

    def __init__(
        self,
        *,
        symbol: str,
        tick_size: float,
        lot_size: float,
        dt_seconds: float,
        config: Mapping[str, Any],
    ) -> None:
        self.symbol = symbol
        self.tick_size = max(tick_size, _EPS)
        self.lot_size = max(lot_size, _EPS)
        self.dt_seconds = max(dt_seconds, _EPS)
        self.rho_min = float(config.get("rho_min", 1e-6))
        self.rho_max = float(config.get("rho_max", 1e3))
        self.quantum_mult = float(config.get("quantum_mult", 1.0))
        self.share_alpha = max(min(float(config.get("share_alpha", 1.0)), 1.0), _EPS)
        half_life = float(config.get("ema_half_life_s", 30.0))
        self.ema_half_life = max(half_life, 1.0)
        features_cfg = (
            config.get("features", {}) if isinstance(config.get("features"), Mapping) else {}
        )
        self.use_ofi = bool(features_cfg.get("use_ofi", True))
        self.use_imbalance = bool(features_cfg.get("use_imbalance", True))
        self.use_sigma = bool(features_cfg.get("use_sigma", True))
        self.use_tod = bool(features_cfg.get("use_tod", True))
        fit_cfg = config.get("fit") if isinstance(config.get("fit"), Mapping) else None
        self._fit_result: HazardFitResult | None = None
        if fit_cfg is not None:
            try:
                self._fit_result = HazardFitResult.from_dict(dict(fit_cfg))
            except Exception:
                self._fit_result = None
        coeffs_cfg = (
            config.get("coefficients", {})
            if isinstance(config.get("coefficients"), Mapping)
            else {}
        )
        mo_cfg = (
            coeffs_cfg.get("market_order", {})
            if isinstance(coeffs_cfg.get("market_order"), Mapping)
            else {}
        )
        cancel_cfg = (
            coeffs_cfg.get("cancel", {}) if isinstance(coeffs_cfg.get("cancel"), Mapping) else {}
        )
        self.coeffs: HazardCoefficients | None = None
        if self._fit_result is None:
            self.coeffs = HazardCoefficients(
                alpha_mo=float(mo_cfg.get("alpha", -2.0)),
                k=float(mo_cfg.get("k", 1.0)),
                beta_spread=float(mo_cfg.get("beta_spread", 0.0)),
                beta_ofi=float(mo_cfg.get("beta_ofi", 0.0)),
                beta_imbalance=float(mo_cfg.get("beta_imbalance", 0.0)),
                beta_depth_lvl=float(mo_cfg.get("beta_depth_lvl", 0.0)),
                beta_sigma=float(mo_cfg.get("beta_sigma", 0.0)),
                beta_tod=float(mo_cfg.get("beta_tod", 0.0)),
                alpha_cancel=float(cancel_cfg.get("alpha", -3.0)),
                gamma_depth_lvl=float(cancel_cfg.get("gamma_depth_lvl", 0.0)),
                gamma_depth_side=float(cancel_cfg.get("gamma_depth_side", 0.0)),
                gamma_sigma=float(cancel_cfg.get("gamma_sigma", 0.0)),
                gamma_tod=float(cancel_cfg.get("gamma_tod", 0.0)),
            )
        else:
            self.rho_min = float(self._fit_result.rho_min)
            self.rho_max = float(self._fit_result.rho_max)
            self.dt_seconds = max(self._fit_result.dt_ms / 1000.0, _EPS)
        rng_seed = config.get("rng_seed")
        self._base_seed = int(rng_seed) if rng_seed is not None else None
        self._spawned = 0
        self._states: Dict[str, _HazardState] = {}
        self._current_ts: datetime | None = None
        self._last_ts: datetime | None = None
        self._ewma_mid: float | None = None
        self._ewma_var: float = 0.0
        self._last_mid: float | None = None
        self._last_best_bid_qty: float = 0.0
        self._last_best_ask_qty: float = 0.0
        self._last_best_bid_price: float | None = None
        self._last_best_ask_price: float | None = None
        self._ofi_value: float = 0.0
        self._rho_samples: List[float] = []
        self._ttf_errors_ms: List[float] = []
        self._fr_abs_error_by_delta: Dict[int, List[float]] = defaultdict(list)
        self._variance_dt_floor = max(float(config.get("variance_dt_floor_s", 0.05)), 1e-6)

    def add_order(self, order: Order, *, book: OrderBook, ts: datetime) -> None:
        queue_ahead = self._depth_at_price(book, order.side, order.price)
        state = _HazardState(
            order=order,
            queue_ahead=max(queue_ahead, 0.0),
            qty_remaining=order.remaining,
            rng=self._spawn_rng(),
            created_at=ts,
            expiry=self._resolve_expiry(order, ts),
            queue_initial=max(queue_ahead, 0.0),
        )
        self._states[order.order_id] = state

    def remove(
        self, order_id: str, *, ts: datetime | None = None, outcome: str | None = None
    ) -> None:
        state = self._states.pop(order_id, None)
        if state is None:
            return
        ts_event = ts or datetime.now(tz=timezone.utc)
        if outcome == "filled":
            self._record_fill_event(state, ts_event)
        elif outcome == "cancelled":
            self._record_cancel_event(state, ts_event)

    def resync(self, *, book: OrderBook) -> None:
        for state in self._states.values():
            depth = self._depth_at_price(book, state.order.side, state.order.price)
            state.queue_ahead = max(depth, 0.0)

    def handle_external_fill(
        self, order_id: str, quantity: float, *, ts: datetime | None = None
    ) -> None:
        state = self._states.get(order_id)
        if state is None:
            return
        ts = ts or datetime.now(tz=timezone.utc)
        state.qty_remaining = max(state.qty_remaining - quantity, 0.0)
        if not state.outcome_recorded:
            self._record_fill_event(state, ts)
        if state.qty_remaining <= _EPS:
            self.remove(order_id, ts=ts, outcome="filled")

    def advance(
        self, *, ts: datetime, book: OrderBook
    ) -> List[HazardFillEvent | HazardCancelEvent]:
        if not self._states:
            self._update_features(book, ts, self.dt_seconds)
            self._current_ts = ts
            return []
        if self._current_ts is None:
            self._current_ts = ts - timedelta(seconds=self.dt_seconds)
        actions: List[HazardFillEvent | HazardCancelEvent] = []
        while self._current_ts + timedelta(seconds=self.dt_seconds) <= ts:
            step_end = self._current_ts + timedelta(seconds=self.dt_seconds)
            actions.extend(self._step(step_end, book, self.dt_seconds))
            self._current_ts = step_end
        remaining = (ts - self._current_ts).total_seconds()
        if remaining > _EPS:
            actions.extend(self._step(ts, book, remaining))
            self._current_ts = ts
        return actions

    def _step(
        self, ts: datetime, book: OrderBook, dt: float
    ) -> List[HazardFillEvent | HazardCancelEvent]:
        self._update_features(book, ts, dt)
        if not self._states:
            return []
        actions: List[HazardFillEvent | HazardCancelEvent] = []
        for order_id, state in list(self._states.items()):
            order = state.order
            if state.expiry is not None and ts >= state.expiry:
                self._record_cancel_event(state, ts, reason="ttl_expired")
                actions.append(
                    HazardCancelEvent(
                        order_id=order_id, order=order, reason="ttl_expired", ts_event=ts
                    )
                )
                self.remove(order_id, ts=ts, outcome="cancelled")
                continue
            depth_lvl = self._depth_at_price(book, order.side, order.price)
            depth_side = self._depth_side(book, order.side, order.price)
            state.queue_ahead = min(state.queue_ahead, depth_lvl)
            features = self._build_features(order, depth_lvl, depth_side)
            rho_mo, rho_cancel = self._compute_rates(
                features, order=order, depth_lvl=depth_lvl, depth_side=depth_side
            )
            quantum = self._quantum(depth_lvl)
            share = self._share(state, depth_lvl)
            self._ensure_prediction(state, features, rho_mo, rho_cancel, depth_lvl, share, quantum)
            depleted = (
                self._sample_poisson((rho_mo + rho_cancel) * dt / quantum, state.rng) * quantum
            )
            if depleted > 0:
                state.queue_ahead = max(state.queue_ahead - depleted, 0.0)
            if state.queue_ahead > _EPS:
                continue
            fills_qty = self._sample_poisson((rho_mo * share) * dt / quantum, state.rng) * quantum
            if fills_qty <= 0:
                continue
            actual = min(state.qty_remaining, fills_qty)
            if actual <= _EPS:
                continue
            state.qty_remaining = max(state.qty_remaining - actual, 0.0)
            price = order.price or self._mid_price(book) or 0.0
            self._record_fill_event(state, ts)
            actions.append(
                HazardFillEvent(
                    order_id=order_id, order=order, price=price, quantity=actual, ts_event=ts
                )
            )
            if state.qty_remaining <= _EPS:
                self.remove(order_id, ts=ts, outcome="filled")
        return actions

    def _ensure_prediction(
        self,
        state: _HazardState,
        features: Mapping[str, float],
        rho_mo: float,
        rho_cancel: float,
        depth_lvl: float,
        share: float,
        quantum: float,
    ) -> None:
        if state.prediction_recorded:
            return
        rho_total = max(rho_mo + rho_cancel, 0.0)
        queue_clear_s = None
        if rho_total > _EPS:
            queue_clear_s = state.queue_initial / rho_total
        fill_share_rate = rho_mo * max(share, _EPS)
        first_fill_s = None
        if fill_share_rate > _EPS:
            first_fill_s = max(quantum, _EPS) / fill_share_rate
        predicted_s = None
        if queue_clear_s is not None and first_fill_s is not None:
            predicted_s = queue_clear_s + first_fill_s
        elif queue_clear_s is not None:
            predicted_s = queue_clear_s
        elif first_fill_s is not None:
            predicted_s = first_fill_s
        if predicted_s is not None:
            state.predicted_ttf_ms = predicted_s * 1000.0
        if rho_total > _EPS:
            state.predicted_fill_prob = min(1.0, max(0.0, rho_mo / rho_total))
            delta_raw = features.get("delta")
            if delta_raw is not None:
                state.delta_ticks = int(round(delta_raw))
        state.prediction_recorded = True
        if rho_total > 0:
            self._rho_samples.append(rho_total)

    def _record_fill_event(self, state: _HazardState, ts: datetime) -> None:
        if state.predicted_ttf_ms is not None and not state.ttf_recorded:
            actual_ms = max((ts - state.created_at).total_seconds() * 1000.0, 0.0)
            self._ttf_errors_ms.append(abs(state.predicted_ttf_ms - actual_ms))
            state.ttf_recorded = True
        self._record_fill_probability(state, filled=True)

    def _record_cancel_event(
        self, state: _HazardState, ts: datetime, *, reason: str | None = None
    ) -> None:
        _ = reason  # reserved for future detailed metrics
        self._record_fill_probability(state, filled=False)

    def _record_fill_probability(self, state: _HazardState, *, filled: bool) -> None:
        if state.outcome_recorded:
            return
        if state.predicted_fill_prob is None:
            state.outcome_recorded = True
            return
        delta = state.delta_ticks if state.delta_ticks is not None else 0
        actual = 1.0 if filled else 0.0
        error_pp = abs(state.predicted_fill_prob - actual) * 100.0
        self._fr_abs_error_by_delta[delta].append(error_pp)
        state.outcome_recorded = True

    def metrics_snapshot(self) -> Dict[str, object]:
        snapshot: Dict[str, object] = {}
        if self._rho_samples:
            snapshot["rho_min"] = min(self._rho_samples)
            snapshot["rho_max"] = max(self._rho_samples)
            snapshot["rho_mean"] = _mean(self._rho_samples)
        if self._ttf_errors_ms:
            snapshot["ttf_mae_ms_pred_vs_obs"] = _mean(self._ttf_errors_ms)
        if self._fr_abs_error_by_delta:
            snapshot["fr_abs_error_pp_by_delta"] = {
                str(delta): _mean(errors)
                for delta, errors in self._fr_abs_error_by_delta.items()
                if errors
            }
        return snapshot

    def _build_features(
        self, order: Order, depth_lvl: float, depth_side: float
    ) -> Mapping[str, float]:
        mid = self._last_mid if self._last_mid is not None else order.price
        spread = self._spread_ticks()
        if order.side is OrderSide.BUY:
            delta = max((mid - order.price) / self.tick_size, 0.0)
        else:
            delta = max((order.price - mid) / self.tick_size, 0.0)
        sigma = max(math.sqrt(self._ewma_var), _EPS) if self.use_sigma else 0.0
        tod = self._tod_scalar() if self.use_tod else 0.0
        return {
            "delta": delta,
            "spread": max(spread, _EPS),
            "depth_lvl": max(depth_lvl, _EPS),
            "depth_side": max(depth_side, _EPS),
            "ofi": self._ofi_value if self.use_ofi else 0.0,
            "imbalance": self._imbalance() if self.use_imbalance else 0.5,
            "sigma": sigma,
            "tod": tod,
        }

    def _feature_vector(
        self,
        order: Order,
        features: Mapping[str, float],
        depth_lvl: float,
        depth_side: float,
        feature_names: Sequence[str],
    ) -> List[float]:
        vector: List[float] = []
        tod_scalar = features.get("tod", 0.0)
        angle = 2 * math.pi * tod_scalar
        size_ratio = order.remaining / max(depth_lvl, self.lot_size)
        for name in feature_names:
            if name == "bias":
                vector.append(1.0)
            elif name == "delta_ticks":
                vector.append(self._ticks_from_best(order))
            elif name == "log_spread":
                vector.append(math.log(features["spread"]))
            elif name == "ofi":
                vector.append(features["ofi"])
            elif name == "imbalance":
                vector.append(features["imbalance"])
            elif name == "log_depth_lvl":
                vector.append(math.log(max(depth_lvl, _EPS)))
            elif name == "log_depth_side":
                vector.append(math.log(max(depth_side, _EPS)))
            elif name == "sigma":
                vector.append(features["sigma"])
            elif name == "side_sign":
                vector.append(1.0 if order.side is OrderSide.BUY else -1.0)
            elif name == "size_ratio":
                vector.append(size_ratio)
            elif name == "tod_sin":
                vector.append(math.sin(angle))
            elif name == "tod_cos":
                vector.append(math.cos(angle))
            else:
                vector.append(0.0)
        return vector

    def _compute_rates(
        self,
        features: Mapping[str, float],
        order: Order | None = None,
        depth_lvl: float | None = None,
        depth_side: float | None = None,
    ) -> tuple[float, float]:
        depth_lvl = float(
            depth_lvl if depth_lvl is not None else features.get("depth_lvl", self.lot_size)
        )
        depth_side = float(
            depth_side if depth_side is not None else features.get("depth_side", depth_lvl)
        )
        if self._fit_result is not None and order is not None:
            return self._compute_rates_from_fit(order, features, depth_lvl, depth_side)
        if self._fit_result is not None and order is None:
            return self.rho_min, self.rho_min
        c = self.coeffs
        if c is None:
            return self.rho_min, self.rho_min
        val_mo = c.alpha_mo - c.k * features["delta"]
        val_mo += c.beta_spread * math.log(features["spread"])
        val_mo += c.beta_ofi * features["ofi"]
        val_mo += c.beta_imbalance * features["imbalance"]
        val_mo += c.beta_depth_lvl * math.log(features["depth_lvl"])
        val_mo += c.beta_sigma * features["sigma"]
        val_mo += c.beta_tod * features["tod"]
        rho_mo = self._clamp(math.exp(val_mo))
        val_cancel = c.alpha_cancel
        val_cancel += c.gamma_depth_lvl * math.log(features["depth_lvl"])
        val_cancel += c.gamma_depth_side * math.log(features["depth_side"])
        val_cancel += c.gamma_sigma * features["sigma"]
        val_cancel += c.gamma_tod * features["tod"]
        rho_cancel = self._clamp(math.exp(val_cancel))
        return rho_mo, rho_cancel

    def _compute_rates_from_fit(
        self,
        order: Order,
        features: Mapping[str, float],
        depth_lvl: float,
        depth_side: float,
    ) -> tuple[float, float]:
        fit = self._fit_result
        if fit is None:
            return self.rho_min, self.rho_min
        vector = self._feature_vector(order, features, depth_lvl, depth_side, fit.feature_names)
        total = sum(beta * value for beta, value in zip(fit.beta_total, vector))
        rho_total = self._clamp(math.exp(total))
        logit = sum(beta * value for beta, value in zip(fit.beta_ratio, vector))
        p_mo = 1.0 / (1.0 + math.exp(-logit))
        p_mo = min(1.0 - _EPS, max(_EPS, p_mo))
        rho_mo = self._clamp(rho_total * p_mo)
        rho_cancel = self._clamp(rho_total * (1.0 - p_mo))
        return rho_mo, rho_cancel

    def _share(self, state: _HazardState, depth_lvl: float) -> float:
        denom = depth_lvl + _EPS
        base = min(1.0, state.qty_remaining / denom)
        return min(self.share_alpha, base)

    def _quantum(self, depth_lvl: float) -> float:
        depth_term = max(depth_lvl * 0.001 * self.quantum_mult, 0.0)
        return max(self.lot_size, depth_term, _EPS)

    def _sample_poisson(self, lam: float, rng: random.Random) -> float:
        if lam <= 0:
            return 0.0
        if lam < 30.0:
            L = math.exp(-lam)
            k = 0
            p = 1.0
            while p > L:
                k += 1
                p *= rng.random()
            return float(max(k - 1, 0))
        std = math.sqrt(lam)
        return max(rng.normalvariate(lam, std), 0.0)

    def _update_features(self, book: OrderBook, ts: datetime, dt: float) -> None:
        prev_bid_qty = self._last_best_bid_qty
        prev_ask_qty = self._last_best_ask_qty
        bid = book.best_bid()
        ask = book.best_ask()
        self._last_best_bid_price = bid[0] if bid else None
        self._last_best_ask_price = ask[0] if ask else None
        self._last_best_bid_qty = bid[1] if bid else 0.0
        self._last_best_ask_qty = ask[1] if ask else 0.0
        self._ofi_value = (self._last_best_bid_qty - prev_bid_qty) - (
            self._last_best_ask_qty - prev_ask_qty
        )
        mid = self._mid_price(book)
        if mid is None:
            self._last_mid = None
            self._last_ts = ts
            return
        if self._ewma_mid is None or self._last_mid is None:
            self._ewma_mid = mid
            self._ewma_var = 0.0
            self._last_mid = mid
            self._last_ts = ts
            return
        decay = math.exp(-math.log(2.0) * dt / self.ema_half_life)
        self._ewma_mid = decay * self._ewma_mid + (1 - decay) * mid
        try:
            log_ret = math.log(mid / max(self._last_mid, _EPS))
        except (ValueError, ZeroDivisionError):
            log_ret = 0.0
        dt_eff = max(dt, self._variance_dt_floor)
        sqrt_dt = math.sqrt(dt_eff)
        scaled = log_ret / sqrt_dt
        self._ewma_var = decay * self._ewma_var + (1 - decay) * (scaled**2)
        self._last_mid = mid
        self._last_ts = ts

    def _mid_price(self, book: OrderBook) -> float | None:
        best_bid = book.best_bid()
        best_ask = book.best_ask()
        if not best_bid or not best_ask:
            return None
        return (best_bid[0] + best_ask[0]) / 2.0

    def _ticks_from_best(self, order: Order) -> float:
        """Distance behind the best quote on the order's side, as in the training set."""

        if order.side is OrderSide.BUY:
            best = self._last_best_bid_price
            distance = best - order.price if best is not None else 0.0
        else:
            best = self._last_best_ask_price
            distance = order.price - best if best is not None else 0.0
        return max(distance / self.tick_size, 0.0)

    def _spread_ticks(self) -> float:
        if self._last_best_bid_price is None or self._last_best_ask_price is None:
            return 1.0
        spread = max(self._last_best_ask_price - self._last_best_bid_price, self.tick_size)
        return max(spread / self.tick_size, _EPS)

    def _imbalance(self) -> float:
        denom = self._last_best_bid_qty + self._last_best_ask_qty
        if denom <= _EPS:
            return 0.5
        return self._last_best_bid_qty / denom

    def _tod_scalar(self) -> float:
        ts = self._last_ts or datetime.now(tz=timezone.utc)
        seconds = ts.hour * 3600 + ts.minute * 60 + ts.second
        return seconds / 86400.0

    def _spawn_rng(self) -> random.Random:
        if self._base_seed is None:
            return random.Random()
        # Order IDs are random, so number the orders to repeat a seeded run.
        self._spawned += 1
        return random.Random(self._base_seed * 1_000_003 + self._spawned)

    def _depth_at_price(self, book: OrderBook, side: OrderSide, price: float) -> float:
        levels = book.bids if side is OrderSide.BUY else book.asks
        tolerance = max(1e-8, price * 1e-8)
        # Search twice as far, so that rounding the bounds cannot leave a level out.
        nearby = levels.between(price - 2 * tolerance, price + 2 * tolerance)
        for level_price, qty in nearby:
            if abs(level_price - price) <= tolerance:
                return max(qty, 0.0)
        return 0.0

    def _depth_side(self, book: OrderBook, side: OrderSide, price: float) -> float:
        if side is OrderSide.BUY:
            levels = book.bids.between(price - _EPS, math.inf)
        else:
            levels = book.asks.between(-math.inf, price + _EPS)
        return sum(qty for _, qty in levels if qty > 0)

    def _clamp(self, value: float) -> float:
        return max(self.rho_min, min(self.rho_max, value))

    def _resolve_expiry(self, order: Order, ts: datetime) -> datetime | None:
        ttl_ms = getattr(order, "ttl_ms", None)
        if ttl_ms is None:
            return None
        return ts + timedelta(milliseconds=float(ttl_ms))


def _mean(values: Sequence[float]) -> float | None:
    seq = [float(v) for v in values if v is not None]
    if not seq:
        return None
    return sum(seq) / len(seq)


__all__ = [
    "HazardQueueModel",
    "HazardFillEvent",
    "HazardCancelEvent",
]
