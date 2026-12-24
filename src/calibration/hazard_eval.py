"""Evaluation helpers for the hazard queue model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Sequence

from calibration.dataset_builder import HazardDataset, HazardSample
from calibration.hazard_fit import HazardFitResult
from simulator.queue_model.hazard import HazardQueueModel

EPS = 1e-9
# Longest time to clear a queue that counts. Beyond it, only "too long" matters.
TTF_CAP_S = 10.0

RateFunction = Callable[[HazardSample], dict[str, float]]


@dataclass(slots=True)
class HazardEvalReport:
    """Aggregated evaluation metrics."""

    ttf_mae_ms: float
    ttf_mape: float
    fill_ratio_mae: dict[float, float]
    fill_ratio_brier: dict[float, float]
    per_delta: dict[int, dict[str, float]]
    monotonic_total: bool
    monotonic_fill: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "ttf_mae_ms": self.ttf_mae_ms,
            "ttf_mape": self.ttf_mape,
            "fill_ratio_mae": self.fill_ratio_mae,
            "fill_ratio_brier": self.fill_ratio_brier,
            "per_delta": self.per_delta,
            "monotonic_total": self.monotonic_total,
            "monotonic_fill": self.monotonic_fill,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HazardEvalReport":
        return cls(
            ttf_mae_ms=float(payload.get("ttf_mae_ms", 0.0)),
            ttf_mape=float(payload.get("ttf_mape", 0.0)),
            fill_ratio_mae=dict(payload.get("fill_ratio_mae", {})),
            fill_ratio_brier=dict(payload.get("fill_ratio_brier", {})),
            per_delta=dict(payload.get("per_delta", {})),
            monotonic_total=bool(payload.get("monotonic_total", False)),
            monotonic_fill=bool(payload.get("monotonic_fill", False)),
        )


class HazardEvaluator:
    """Computes offline evaluation metrics for a fitted hazard model.

    ``rates`` replaces the rates of the fit, to score another model on the same samples.
    """

    def __init__(self, fit: HazardFitResult, *, rates: RateFunction | None = None) -> None:
        from calibration.hazard_fit import HazardFitter

        self.fit = fit
        self._feature_helper = HazardFitter(rho_min=fit.rho_min, rho_max=fit.rho_max)
        self._rates = rates or self._predict_rates

    def evaluate(self, dataset: HazardDataset) -> HazardEvalReport:
        if not dataset.samples:
            raise ValueError("Dataset is empty; cannot evaluate")

        ttf_errors = []
        ttf_percent = []
        fill_mae: Dict[float, list[float]] = {h: [] for h in dataset.horizons}
        fill_brier: Dict[float, list[float]] = {h: [] for h in dataset.horizons}
        per_delta: Dict[int, Dict[str, list[float]]] = {}
        avg_rates: Dict[int, list[float]] = {}

        for sample in dataset.samples:
            rates = self._rates(sample)
            predicted_ttf = self._predict_ttf(sample, rates)
            actual_ttf = min(sample.ttf, TTF_CAP_S)
            ttf_errors.append(abs(predicted_ttf - actual_ttf))
            ttf_percent.append(abs(predicted_ttf - actual_ttf) / max(actual_ttf, EPS))

            for horizon, actual_ratio in sample.fill_ratios.items():
                predicted_ratio = self._predict_fill_ratio(sample, rates, horizon)
                fill_mae[horizon].append(abs(predicted_ratio - actual_ratio))
                fill_brier[horizon].append((predicted_ratio - actual_ratio) ** 2)

            delta_bucket = sample.delta_ticks
            bucket = per_delta.setdefault(delta_bucket, {"ttf": [], "fill": []})
            bucket["ttf"].append(abs(predicted_ttf - actual_ttf))
            bucket["fill"].append(
                abs(
                    self._predict_fill_ratio(sample, rates, dataset.horizons[0])
                    - sample.fill_ratios[dataset.horizons[0]]
                )
            )
            avg_rates.setdefault(delta_bucket, []).append(rates["total"])

        ttf_mae_ms = 1000.0 * (sum(ttf_errors) / max(len(ttf_errors), 1))
        ttf_mape = sum(ttf_percent) / max(len(ttf_percent), 1)
        fill_ratio_mae = {
            horizon: sum(errors) / max(len(errors), 1) for horizon, errors in fill_mae.items()
        }
        fill_ratio_brier = {
            horizon: sum(values) / max(len(values), 1) for horizon, values in fill_brier.items()
        }

        per_delta_stats = {
            delta: {
                "ttf_mae_ms": 1000.0 * (sum(values["ttf"]) / max(len(values["ttf"]), 1)),
                "fill_mae": sum(values["fill"]) / max(len(values["fill"]), 1),
            }
            for delta, values in per_delta.items()
        }

        monotonic_total = self._is_non_increasing(
            [sum(rates) / max(len(rates), 1) for _, rates in sorted(avg_rates.items())]
        )
        monotonic_fill = self._is_non_increasing(
            [per_delta_stats[d]["fill_mae"] for d in sorted(per_delta_stats)]
        )

        return HazardEvalReport(
            ttf_mae_ms=ttf_mae_ms,
            ttf_mape=ttf_mape,
            fill_ratio_mae=fill_ratio_mae,
            fill_ratio_brier=fill_ratio_brier,
            per_delta=per_delta_stats,
            monotonic_total=monotonic_total,
            monotonic_fill=monotonic_fill,
        )

    def _feature_vector(self, sample: HazardSample) -> list[float]:
        return self._feature_helper._feature_vector(sample, self.fit.feature_names)  # type: ignore[attr-defined]

    def _linear_combination(self, sample: HazardSample, coefficients: Sequence[float]) -> float:
        features = self._feature_vector(sample)
        return float(sum(w * x for w, x in zip(coefficients, features)))

    def _predict_rates(self, sample: HazardSample) -> dict[str, float]:
        value_total = self._linear_combination(sample, self.fit.beta_total)
        rho_total = min(self.fit.rho_max, max(self.fit.rho_min, math.exp(value_total)))
        value_ratio = self._linear_combination(sample, self.fit.beta_ratio)
        p = 1.0 / (1.0 + math.exp(-value_ratio))
        rho_mo = min(rho_total, max(self.fit.rho_min, rho_total * p))
        rho_cancel = max(self.fit.rho_min, rho_total - rho_mo)
        return {"total": rho_total, "mo": rho_mo, "cancel": rho_cancel}

    def _predict_ttf(self, sample: HazardSample, rates: dict[str, float]) -> float:
        rho_total = max(rates["total"], EPS)
        return min(sample.queue_ahead / rho_total, TTF_CAP_S)

    def _predict_fill_ratio(
        self, sample: HazardSample, rates: dict[str, float], horizon: float
    ) -> float:
        rho_mo = rates["mo"]
        rho_cancel = rates["cancel"]
        queue_after_cancel = max(sample.queue_ahead - rho_cancel * horizon, 0.0)
        available_aggr = max(rho_mo * horizon - queue_after_cancel, 0.0)
        return min(1.0, available_aggr / max(sample.order_size, EPS))

    @staticmethod
    def _is_non_increasing(values: list[float]) -> bool:
        return all(x >= y - 1e-9 for x, y in zip(values, values[1:]))


@dataclass(slots=True)
class HazardComparison:
    """Errors of a fit and of the models it has to beat, on the same unseen samples."""

    horizon_s: float
    time_error_s: dict[str, float]
    fill_brier: dict[str, float]

    @property
    def fit_wins(self) -> bool:
        return all(
            errors["fit"] < error
            for errors in (self.time_error_s, self.fill_brier)
            for name, error in errors.items()
            if name != "fit"
        )

    def lines(self) -> list[str]:
        header = f"{'model':<12}{'time error (s)':>16}{f'fill Brier {self.horizon_s:g}s':>16}"
        return [header] + [
            f"{name:<12}{self.time_error_s[name]:>16.3f}{self.fill_brier[name]:>16.4f}"
            for name in self.time_error_s
        ]


def compare_models(
    fit: HazardFitResult,
    *,
    training: HazardDataset,
    validation: HazardDataset,
    hazard_config: Mapping[str, Any],
    tick_size: float,
) -> HazardComparison:
    """Score ``fit`` against a constant rate and the configured coefficients."""

    horizon = max(validation.horizons)
    models: dict[str, RateFunction | None] = {
        "fit": None,
        "constant": _constant_rates(training),
        "configured": _configured_rates(hazard_config, tick_size),
    }
    reports = {
        name: HazardEvaluator(fit, rates=rates).evaluate(validation)
        for name, rates in models.items()
    }
    return HazardComparison(
        horizon_s=horizon,
        time_error_s={name: report.ttf_mae_ms / 1000.0 for name, report in reports.items()},
        fill_brier={name: report.fill_ratio_brier[horizon] for name, report in reports.items()},
    )


def _constant_rates(training: HazardDataset) -> RateFunction:
    seconds = sum(sample.window_s for sample in training.samples)
    total = sum(sample.delta_qty_total for sample in training.samples) / seconds
    aggressive = sum(sample.delta_qty_aggr for sample in training.samples) / seconds
    rates = {"total": total, "mo": aggressive, "cancel": total - aggressive}
    return lambda _sample: rates


def _configured_rates(hazard_config: Mapping[str, Any], tick_size: float) -> RateFunction:
    """Rates that the engine uses when no fit is stored."""

    model = HazardQueueModel(
        symbol="", tick_size=tick_size, lot_size=EPS, dt_seconds=1.0, config=hazard_config
    )

    def rates(sample: HazardSample) -> dict[str, float]:
        ts = sample.ts
        rho_mo, rho_cancel = model._compute_rates(
            {
                # The configured coefficients measure distance from the mid.
                "delta": sample.delta_ticks + sample.spread_ticks / 2.0,
                "spread": sample.spread_ticks,
                "depth_lvl": max(sample.depth_level, EPS),
                "depth_side": max(sample.depth_side, EPS),
                "ofi": sample.ofi if model.use_ofi else 0.0,
                "imbalance": sample.imbalance if model.use_imbalance else 0.5,
                "sigma": sample.sigma if model.use_sigma else 0.0,
                "tod": (
                    (ts.hour * 3600 + ts.minute * 60 + ts.second) / 86_400.0
                    if model.use_tod
                    else 0.0
                ),
            }
        )
        return {"total": rho_mo + rho_cancel, "mo": rho_mo, "cancel": rho_cancel}

    return rates


__all__ = ["HazardComparison", "HazardEvaluator", "HazardEvalReport", "compare_models"]
