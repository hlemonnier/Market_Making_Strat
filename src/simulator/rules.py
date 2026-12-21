"""Paper trading rules configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from core.config import Settings


@dataclass(slots=True)
class PaperRules:
    fill_mode: str
    partials_enabled: bool
    walk_the_book: bool
    queue_model: str
    dt_ms: int
    latency_place_ms: int
    latency_cancel_ms: int
    latency_jitter_ms: int
    trigger_buy_stop: str
    trigger_sell_stop: str
    tif_allowed: set[str]
    maker_fee_bps: float
    taker_fee_bps: float
    maker_fill_ratio: float
    mark_mode: str
    hours_enabled: bool
    risk: Mapping[str, Any]
    hazard: Mapping[str, Any]

    @classmethod
    def from_settings(cls, settings: Settings, *, symbol: str) -> "PaperRules":
        paper_cfg = settings.paper or {}
        engine_cfg = paper_cfg.get("engine", {})
        latency_cfg = engine_cfg.get("latency", {})
        trigger_cfg = engine_cfg.get("trigger_side", {})
        tif_allowed: Sequence[str] = engine_cfg.get("tif_allowed", ["DAY"])
        fees_cfg = paper_cfg.get("fees", {})
        risk_cfg = paper_cfg.get("risk", {})
        hours_cfg = paper_cfg.get("hours", {})
        hazard_cfg = paper_cfg.get("hazard", {})

        tif_set = {t.upper() for t in tif_allowed}
        return cls(
            fill_mode=str(engine_cfg.get("fill_mode", "L1")),
            partials_enabled=bool(engine_cfg.get("partials_enabled", False)),
            walk_the_book=bool(engine_cfg.get("walk_the_book", False)),
            queue_model=str(engine_cfg.get("queue_model", "none")),
            dt_ms=int(engine_cfg.get("dt_ms", 100)),
            latency_place_ms=int(latency_cfg.get("place_ms", 0)),
            latency_cancel_ms=int(latency_cfg.get("cancel_ms", 0)),
            latency_jitter_ms=int(latency_cfg.get("jitter_ms", 0)),
            trigger_buy_stop=str(trigger_cfg.get("buy_stop", "ask")),
            trigger_sell_stop=str(trigger_cfg.get("sell_stop", "bid")),
            tif_allowed=tif_set,
            maker_fee_bps=float(fees_cfg.get("maker_bps", 0.0)),
            taker_fee_bps=float(fees_cfg.get("taker_bps", 0.0)),
            maker_fill_ratio=max(0.0, min(1.0, float(fees_cfg.get("maker_probability", 0.5)))),
            mark_mode=str(paper_cfg.get("mark_mode", "bid_ask")),
            hours_enabled=bool(hours_cfg.get("enabled", True)),
            risk=risk_cfg,
            hazard=hazard_cfg,
        )


__all__ = ["PaperRules"]
