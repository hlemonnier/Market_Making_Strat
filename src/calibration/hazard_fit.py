"""Fitting routines for the hazard-based queue model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from calibration.dataset_builder import HazardDataset, HazardSample
from core.types import OrderSide

EPS = 1e-9


@dataclass(slots=True)
class HazardFitResult:
    """Parameterisation of the hazard model resulting from offline fit."""

    feature_names: tuple[str, ...]
    beta_total: tuple[float, ...]
    beta_ratio: tuple[float, ...]
    dt_ms: int
    rho_min: float
    rho_max: float
    metadata: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": list(self.feature_names),
            "beta_total": list(self.beta_total),
            "beta_ratio": list(self.beta_ratio),
            "dt_ms": self.dt_ms,
            "rho_min": self.rho_min,
            "rho_max": self.rho_max,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HazardFitResult":
        return cls(
            feature_names=tuple(payload["feature_names"]),
            beta_total=tuple(payload["beta_total"]),
            beta_ratio=tuple(payload["beta_ratio"]),
            dt_ms=int(payload["dt_ms"]),
            rho_min=float(payload["rho_min"]),
            rho_max=float(payload["rho_max"]),
            metadata=dict(payload.get("metadata", {})),
        )


class HazardFitter:
    """Fits GLM-style coefficients for the hazard model."""

    DEFAULT_FEATURES = (
        "bias",
        "delta_ticks",
        "log_spread",
        "ofi",
        "imbalance",
        "log_depth_lvl",
        "log_depth_side",
        "sigma",
        "side_sign",
        "size_ratio",
        "tod_sin",
        "tod_cos",
    )

    def __init__(self, *, rho_min: float, rho_max: float) -> None:
        self.rho_min = rho_min
        self.rho_max = rho_max

    def fit(self, dataset: HazardDataset) -> HazardFitResult:
        if not dataset.samples:
            raise ValueError("Dataset is empty; cannot fit hazard model")

        feature_names = self.DEFAULT_FEATURES
        X_rows = [self._feature_vector(sample, feature_names) for sample in dataset.samples]

        y_total = [
            math.log(max(s.delta_qty_total / max(s.window_s, EPS), EPS)) for s in dataset.samples
        ]
        beta_total = self._least_squares(X_rows, y_total)

        ratios = []
        for sample in dataset.samples:
            total = sample.delta_qty_total
            aggressive = sample.delta_qty_aggr
            if total <= EPS:
                ratios.append(math.log(EPS / (1 - EPS)))
            else:
                p = min(1 - EPS, max(EPS, aggressive / total))
                ratios.append(math.log(p / (1 - p)))
        beta_ratio = self._least_squares(X_rows, ratios)

        metadata = {
            "sample_count": float(len(dataset.samples)),
            "window_s": float(dataset.samples[0].window_s),
        }

        return HazardFitResult(
            feature_names=feature_names,
            beta_total=tuple(beta_total),
            beta_ratio=tuple(beta_ratio),
            dt_ms=dataset.dt_ms,
            rho_min=self.rho_min,
            rho_max=self.rho_max,
            metadata=metadata,
        )

    def _least_squares(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
        rows = len(X)
        cols = len(X[0]) if rows else 0
        ata = [[0.0 for _ in range(cols)] for _ in range(cols)]
        aty = [0.0 for _ in range(cols)]
        for row, target in zip(X, y):
            for i in range(cols):
                ati = row[i]
                aty[i] += ati * target
                for j in range(cols):
                    ata[i][j] += ati * row[j]
        return self._solve_linear_system(ata, aty)

    @staticmethod
    def _solve_linear_system(
        matrix: Sequence[Sequence[float]], vector: Sequence[float]
    ) -> list[float]:
        n = len(vector)
        aug = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
        for i in range(n):
            pivot = aug[i][i]
            if abs(pivot) < EPS:
                for k in range(i + 1, n):
                    if abs(aug[k][i]) > abs(pivot):
                        aug[i], aug[k] = aug[k], aug[i]
                        pivot = aug[i][i]
                        break
            pivot = aug[i][i] if abs(aug[i][i]) > EPS else EPS
            factor = pivot
            for j in range(i, n + 1):
                aug[i][j] /= factor
            for k in range(n):
                if k == i:
                    continue
                multiplier = aug[k][i]
                if multiplier == 0:
                    continue
                for j in range(i, n + 1):
                    aug[k][j] -= multiplier * aug[i][j]
        return [aug[i][n] for i in range(n)]

    def _feature_vector(self, sample: HazardSample, feature_names: Sequence[str]) -> list[float]:
        vector: list[float] = []
        for name in feature_names:
            if name == "bias":
                vector.append(1.0)
            elif name == "delta_ticks":
                vector.append(float(sample.delta_ticks))
            elif name == "log_spread":
                vector.append(math.log(max(sample.spread_ticks, EPS)))
            elif name == "ofi":
                vector.append(sample.ofi)
            elif name == "imbalance":
                vector.append(sample.imbalance)
            elif name == "log_depth_lvl":
                vector.append(math.log(max(sample.depth_level, EPS)))
            elif name == "log_depth_side":
                vector.append(math.log(max(sample.depth_side, EPS)))
            elif name == "sigma":
                vector.append(sample.sigma)
            elif name == "side_sign":
                vector.append(1.0 if sample.side is OrderSide.BUY else -1.0)
            elif name == "size_ratio":
                vector.append(sample.size_ratio)
            elif name == "tod_sin":
                vector.append(sample.tod_sin)
            elif name == "tod_cos":
                vector.append(sample.tod_cos)
            else:  # pragma: no cover - safeguard for future features
                vector.append(0.0)
        return vector


def serialize_fit(result: HazardFitResult) -> str:
    return json.dumps(result.to_dict(), sort_keys=True)


def deserialize_fit(payload: str) -> HazardFitResult:
    data = json.loads(payload)
    return HazardFitResult.from_dict(data)


__all__ = [
    "HazardFitResult",
    "HazardFitter",
    "deserialize_fit",
    "serialize_fit",
]
