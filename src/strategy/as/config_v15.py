"""Configuration parsing helpers for the V1.5 strategy flavour."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


@dataclass(slots=True)
class ReplaceWeights:
    drift: float = 0.2
    ofi: float = 0.2
    vol: float = 0.2
    spread_gap: float = 0.2
    ttl: float = 0.2

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ReplaceWeights":
        if data is None:
            return cls()
        return cls(
            drift=_float(data.get("drift"), 0.2),
            ofi=_float(data.get("ofi"), 0.2),
            vol=_float(data.get("vol"), 0.2),
            spread_gap=_float(data.get("spread_gap"), 0.2),
            ttl=_float(data.get("ttl"), 0.2),
        )

    def normalized(self) -> "ReplaceWeights":
        total = self.drift + self.ofi + self.vol + self.spread_gap + self.ttl
        if total <= 1e-9:
            return ReplaceWeights(drift=0.0, ofi=0.0, vol=0.0, spread_gap=0.0, ttl=0.0)
        return ReplaceWeights(
            drift=self.drift / total,
            ofi=self.ofi / total,
            vol=self.vol / total,
            spread_gap=self.spread_gap / total,
            ttl=self.ttl / total,
        )


@dataclass(slots=True)
class ReplaceConfig:
    weights: ReplaceWeights
    theta: float
    min_hold_ms: int

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ReplaceConfig":
        weights = ReplaceWeights.from_mapping((data or {}).get("w"))
        theta = _float((data or {}).get("theta"), 0.65)
        min_hold_ms = _int((data or {}).get("min_hold_ms"), 400)
        return cls(weights=weights.normalized(), theta=theta, min_hold_ms=min_hold_ms)


@dataclass(slots=True)
class SkewConfig:
    use_ofi: bool
    beta_ofi_bps: float
    use_imbalance: bool
    beta_imb_bps: float
    max_shift_bps: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "SkewConfig":
        data = data or {}
        return cls(
            use_ofi=_bool(data.get("use_ofi"), True),
            beta_ofi_bps=_float(data.get("beta_ofi_bps"), 0.0),
            use_imbalance=_bool(data.get("use_imbalance"), False),
            beta_imb_bps=_float(data.get("beta_imb_bps"), 0.0),
            max_shift_bps=_float(data.get("max_shift_bps"), 1.0),
        )


@dataclass(slots=True)
class GateConfig:
    """Moves of the mid over 200 ms that stop quoting on both sides, or on one."""

    skip_ticks: float
    one_side_ticks: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "GateConfig":
        data = data or {}
        return cls(
            skip_ticks=_float(data.get("skip_ticks"), 0.8),
            one_side_ticks=_float(data.get("one_side_ticks"), 0.3),
        )


@dataclass(slots=True)
class TauConfig:
    enable: bool
    base_s: float
    sigma_target: float | str
    lambda_inv: float
    min_s: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "TauConfig":
        data = data or {}
        return cls(
            enable=_bool(data.get("enable"), False),
            base_s=_float(data.get("base_s"), 2.0),
            sigma_target=data.get("sigma_target", 0.0),
            lambda_inv=_float(data.get("lambda_inv"), 0.5),
            min_s=_float(data.get("min_s"), 0.3),
        )


@dataclass(slots=True)
class SizingConfig:
    qahead_ref_multiplier: float
    floor: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "SizingConfig":
        data = data or {}
        return cls(
            qahead_ref_multiplier=_float(data.get("qahead_ref_multiplier"), 1.0),
            floor=_float(data.get("floor"), 0.0),
        )


@dataclass(slots=True)
class KillSwitchV15Config:
    maker_share_min_pct: float
    drawdown_usd: float
    sigma_p99: float
    cancels_per_min_max: int
    tox_bps_500ms: float
    tox_min_fills: int
    cooldown_s: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "KillSwitchV15Config":
        data = data or {}
        return cls(
            maker_share_min_pct=_float(data.get("maker_share_min_pct"), 0.0),
            drawdown_usd=_float(data.get("dd_usd"), -1_000.0),
            sigma_p99=_float(data.get("sigma_p99"), 1.0),
            cancels_per_min_max=_int(data.get("cancels_per_min_max"), 1_000_000),
            tox_bps_500ms=_float(data.get("tox_bps_500ms"), -10.0),
            tox_min_fills=_int(data.get("tox_min_fills"), 1),
            cooldown_s=_float(data.get("cooldown_s"), 60.0),
        )


@dataclass(slots=True)
class ToxicityConfig:
    horizon_ms: int

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ToxicityConfig":
        data = data or {}
        return cls(horizon_ms=_int(data.get("horizon_ms"), 500))


@dataclass(slots=True)
class LatencyConfig:
    enable: bool
    lookback_ms: int
    max_shift_ticks: int
    place_latency_ms: int

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "LatencyConfig":
        data = data or {}
        return cls(
            enable=_bool(data.get("enable"), False),
            lookback_ms=_int(data.get("lookback_ms"), 200),
            max_shift_ticks=_int(data.get("max_shift_ticks"), 1),
            place_latency_ms=_int(data.get("place_latency_ms"), 100),
        )


@dataclass(slots=True)
class PeggingConfig:
    mode: str
    min_spread_ticks: int

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "PeggingConfig":
        data = data or {}
        return cls(
            mode=str(data.get("mode", "none")).strip().lower(),
            min_spread_ticks=_int(data.get("min_spread_ticks"), 1),
        )


@dataclass(slots=True)
class V15Config:
    replace: ReplaceConfig
    skew: SkewConfig
    gate: GateConfig
    tau: TauConfig
    sizing: SizingConfig
    killswitch: KillSwitchV15Config
    toxicity: ToxicityConfig
    latency: LatencyConfig
    pegging: PeggingConfig

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "V15Config":
        data = data or {}
        return cls(
            replace=ReplaceConfig.from_mapping(data.get("replace")),
            skew=SkewConfig.from_mapping(data.get("skew")),
            gate=GateConfig.from_mapping(data.get("gate")),
            tau=TauConfig.from_mapping(data.get("tau")),
            sizing=SizingConfig.from_mapping(data.get("sizing")),
            killswitch=KillSwitchV15Config.from_mapping(data.get("killswitch")),
            toxicity=ToxicityConfig.from_mapping(data.get("toxicity")),
            latency=LatencyConfig.from_mapping(data.get("latency")),
            pegging=PeggingConfig.from_mapping(data.get("pegging")),
        )


__all__ = [
    "V15Config",
    "ReplaceConfig",
    "ReplaceWeights",
    "SkewConfig",
    "GateConfig",
    "TauConfig",
    "SizingConfig",
    "KillSwitchV15Config",
    "ToxicityConfig",
    "LatencyConfig",
    "PeggingConfig",
]
