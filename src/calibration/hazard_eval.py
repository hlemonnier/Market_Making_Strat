"""Evaluation helpers for the hazard queue model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

from calibration.dataset_builder import HazardDataset, HazardSample
from calibration.hazard_fit import HazardFitResult

EPS = 1e-9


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
    """Computes offline evaluation metrics for a fitted hazard model."""

    def __init__(self, fit: HazardFitResult) -> None:
        from calibration.hazard_fit import HazardFitter

        self.fit = fit
        self._feature_helper = HazardFitter(rho_min=fit.rho_min, rho_max=fit.rho_max)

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
            rates = self._predict_rates(sample)
            predicted_ttf = self._predict_ttf(sample, rates)
            actual_ttf = min(sample.ttf, 10.0)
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
        return sample.queue_ahead / rho_total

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


__all__ = ["HazardEvaluator", "HazardEvalReport"]
