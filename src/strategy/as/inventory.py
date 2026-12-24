"""Inventory tracking and kill-switch logic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from typing import Deque, Optional, Tuple

from core.types import Fill, OrderSide

from .config_v15 import KillSwitchV15Config


@dataclass(slots=True)
class KillSwitchConfig:
    max_drawdown_usd: float
    max_sigma_p99: float
    max_cancels_per_min: int


class InventoryManager:
    """Track inventory, realized PnL et bornes de risque avancées."""

    _MAKER_WINDOW = timedelta(minutes=5)
    _TOXICITY_WINDOW = timedelta(minutes=5)
    _CANCEL_WINDOW = timedelta(minutes=1)

    def __init__(
        self,
        *,
        qmax: float,
        kill_switch: KillSwitchConfig,
        advanced: KillSwitchV15Config | None = None,
    ) -> None:
        self.qmax = max(qmax, 1e-9)
        self.kill_switch_cfg = kill_switch
        self.kill_switch_adv = advanced or KillSwitchV15Config.from_mapping({})

        self.inventory = 0.0
        self.cash = 0.0
        self.max_equity = 0.0
        self._current_drawdown = 0.0

        self.cancel_timestamps: Deque[datetime] = deque()
        self._fill_samples: Deque[Tuple[datetime, bool]] = deque()
        self._toxicity_samples: Deque[Tuple[datetime, float]] = deque()
        self._toxicity_total = Fraction()  # Exact, so removing old samples leaves no residue.
        self._session_toxicity = 0.0
        self._session_toxicity_count = 0

        self._killswitched_until: datetime | None = None
        self._kill_reason: str | None = None

    # ------------------------------------------------------------------
    # Basic accounting
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.inventory = 0.0
        self.cash = 0.0
        self.max_equity = 0.0
        self._current_drawdown = 0.0
        self.cancel_timestamps.clear()
        self._fill_samples.clear()
        self._toxicity_samples.clear()
        self._toxicity_total = Fraction()
        self._killswitched_until = None
        self._kill_reason = None

    def record_fill(self, fill: Fill) -> None:
        qty = fill.quantity
        if fill.side is OrderSide.BUY:
            self.inventory += qty
            self.cash -= fill.price * qty + fill.fee
        else:
            self.inventory -= qty
            self.cash += fill.price * qty - fill.fee

        ts = fill.ts_event
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        is_maker = str(fill.liquidity).lower() == "maker"
        self._fill_samples.append((ts, is_maker))
        self._prune_pairs(self._fill_samples, self._MAKER_WINDOW, ts)

    def equity(self, mid: float | None) -> float:
        if mid is None:
            return self.cash
        return self.cash + self.inventory * mid

    def check_drawdown(self, mid: float | None) -> None:
        equity = self.equity(mid)
        self.max_equity = max(self.max_equity, equity)
        self._current_drawdown = equity - self.max_equity

    def record_cancel(self, ts: datetime) -> None:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        self.cancel_timestamps.append(ts)
        self._prune_datetimes(self.cancel_timestamps, self._CANCEL_WINDOW, ts)

    def record_toxicity(self, ts: datetime, tox_bps: float) -> None:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        self._toxicity_samples.append((ts, tox_bps))
        self._toxicity_total += Fraction(tox_bps)
        self._session_toxicity += tox_bps
        self._session_toxicity_count += 1
        self._prune_toxicity(ts)

    # ------------------------------------------------------------------
    # Kill switch evaluation
    # ------------------------------------------------------------------
    def kill_switch_triggered(self, *, sigma: float, now: datetime | None = None) -> bool:
        now = self._ensure_ts(now)

        if self._killswitched_until is not None:
            if now < self._killswitched_until:
                return True
            self._killswitched_until = None
            self._kill_reason = None
            # Nothing traded meanwhile, so the fills that stopped us would stop us again.
            self._fill_samples.clear()
            self._toxicity_samples.clear()
            self._toxicity_total = Fraction()

        triggers: list[str] = []
        adv = self.kill_switch_adv

        sigma_threshold = min(self.kill_switch_cfg.max_sigma_p99, adv.sigma_p99)
        if sigma > sigma_threshold:
            triggers.append("sigma")

        drawdown_threshold = -abs(self.kill_switch_cfg.max_drawdown_usd)
        if (
            self._current_drawdown <= drawdown_threshold
            or self._current_drawdown <= adv.drawdown_usd
        ):
            triggers.append("drawdown")

        cancels_per_min = self._cancels_per_min(now)
        if cancels_per_min > min(self.kill_switch_cfg.max_cancels_per_min, adv.cancels_per_min_max):
            triggers.append("cancels")

        maker_share = self._maker_share_pct(now)
        if maker_share is not None and maker_share < adv.maker_share_min_pct:
            triggers.append("maker_share")

        tox_mean = self._toxicity_mean(now)
        enough_fills = len(self._toxicity_samples) >= adv.tox_min_fills
        if tox_mean is not None and enough_fills and tox_mean <= adv.tox_bps_500ms:
            triggers.append("toxicity")

        if triggers:
            self._killswitched_until = now + timedelta(seconds=max(adv.cooldown_s, 1.0))
            self._kill_reason = triggers[0]
            return True
        return False

    def kill_switch_reason(self) -> Optional[str]:
        return self._kill_reason

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def side_allowed(self, side: OrderSide) -> bool:
        if side is OrderSide.BUY and self.inventory >= self.qmax:
            return False
        if side is OrderSide.SELL and self.inventory <= -self.qmax:
            return False
        return True

    def reduces(self, side: OrderSide) -> bool:
        """Tell whether a fill on ``side`` brings the position closer to zero."""

        return self.inventory < 0 if side is OrderSide.BUY else self.inventory > 0

    def metrics_snapshot(self, now: datetime | None = None) -> dict[str, float | str | None]:
        ts = self._ensure_ts(now)
        maker_share = self._maker_share_pct(ts)
        tox_mean = self._toxicity_mean(ts)
        cancels = self._cancels_per_min(ts)
        kill_until = self._killswitched_until
        killswitch_active = 1 if kill_until is not None and ts < kill_until else 0
        kill_cooldown_s = None
        if kill_until is not None:
            kill_cooldown_s = max((kill_until - ts).total_seconds(), 0.0)
        return {
            "inventory": self.inventory,
            "cash": self.cash,
            "maker_share_pct_5m": maker_share,
            "toxic_bps_500ms_mean": tox_mean,
            "toxic_bps_500ms_session_mean": (
                self._session_toxicity / self._session_toxicity_count
                if self._session_toxicity_count
                else None
            ),
            "cancels_per_min": float(cancels),
            "killswitch_active": killswitch_active,
            "killswitch_reason": self._kill_reason,
            "killswitch_cooldown_s": kill_cooldown_s,
        }

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------
    def _cancels_per_min(self, now: datetime) -> int:
        self._prune_datetimes(self.cancel_timestamps, self._CANCEL_WINDOW, now)
        return len(self.cancel_timestamps)

    def _maker_share_pct(self, now: datetime) -> Optional[float]:
        self._prune_pairs(self._fill_samples, self._MAKER_WINDOW, now)
        total = len(self._fill_samples)
        if total == 0:
            return None
        maker = sum(1 for _, is_maker in self._fill_samples if is_maker)
        return 100.0 * maker / total

    def _toxicity_mean(self, now: datetime) -> Optional[float]:
        self._prune_toxicity(now)
        if not self._toxicity_samples:
            return None
        return float(self._toxicity_total / len(self._toxicity_samples))

    def _prune_toxicity(self, now: datetime) -> None:
        while self._toxicity_samples and now - self._toxicity_samples[0][0] > self._TOXICITY_WINDOW:
            _, tox_bps = self._toxicity_samples.popleft()
            self._toxicity_total -= Fraction(tox_bps)

    def _prune_datetimes(self, series: Deque[datetime], window: timedelta, now: datetime) -> None:
        while series and now - series[0] > window:
            series.popleft()

    def _prune_pairs(
        self,
        series: Deque[Tuple[datetime, bool]],
        window: timedelta,
        now: datetime,
    ) -> None:
        while series and now - series[0][0] > window:
            series.popleft()

    def _ensure_ts(self, ts: datetime | None) -> datetime:
        if ts is None:
            ts = datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts


__all__ = ["InventoryManager", "KillSwitchConfig"]
