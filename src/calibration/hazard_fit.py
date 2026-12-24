"""Fitting routines for the hazard-based queue model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from calibration.dataset_builder import HazardDataset, HazardSample
from core.types import OrderSide

EPS = 1e-9
RIDGE = 1e-3  # chosen in docs/research/hazard_calibration_2026-12.md

Array = NDArray[np.float64]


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

    @property
    def validated(self) -> bool:
        """Whether the fit beat the other models on data it had not seen."""

        return bool(self.metadata.get("validated"))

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
    """Fit depletion rates with generalised linear models.

    The total rate has a Poisson likelihood with a log link, so steps without depletion count
    as zeros instead of the logarithm of a tiny number. The aggressive share of depletion has
    a logistic model, weighted by the quantity that left the queue.
    """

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
        features = np.array([self._feature_vector(s, feature_names) for s in dataset.samples])
        times = [sample.ts for sample in dataset.samples]
        if max(times) - min(times) < timedelta(days=1):
            # A daily cycle cannot be told apart from the level of a shorter window.
            for name in ("tod_sin", "tod_cos"):
                features[:, feature_names.index(name)] = 0.0

        total = np.array([s.delta_qty_total / max(s.window_s, EPS) for s in dataset.samples])
        aggressive = np.array([s.delta_qty_aggr / max(s.window_s, EPS) for s in dataset.samples])
        active = total > EPS
        if not active.any():
            raise ValueError("No queue lost any quantity; cannot fit hazard model")
        beta_total = _fit_glm(
            features,
            total,
            np.ones(len(total)),
            inverse_link=np.exp,
            variance=lambda mean: mean,
            start=math.log(total.mean()),
        )
        share = np.clip(aggressive[active] / total[active], 0.0, 1.0)
        quantity = total[active] / total[active].mean()
        average = min(max(float(np.average(share, weights=quantity)), 1e-6), 1.0 - 1e-6)
        beta_ratio = _fit_glm(
            features[active],
            share,
            quantity,
            inverse_link=lambda eta: 1.0 / (1.0 + np.exp(-eta)),
            variance=lambda mean: mean * (1.0 - mean),
            start=math.log(average / (1.0 - average)),
        )

        metadata = {
            "sample_count": float(len(dataset.samples)),
            "window_s": float(dataset.samples[0].window_s),
        }

        return HazardFitResult(
            feature_names=feature_names,
            beta_total=tuple(beta_total.tolist()),
            beta_ratio=tuple(beta_ratio.tolist()),
            dt_ms=dataset.dt_ms,
            rho_min=self.rho_min,
            rho_max=self.rho_max,
            metadata=metadata,
        )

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


def _fit_glm(
    features: Array,
    target: Array,
    weights: Array,
    *,
    inverse_link: Callable[[Array], Array],
    variance: Callable[[Array], Array],
    start: float,
    iterations: int = 100,
) -> Array:
    """Fit a GLM with a canonical link by penalised iteratively reweighted least squares.

    The first column is the bias, which begins at ``start`` and is not penalised. The others are standardised first, and
    a constant column gets a zero coefficient.
    """

    centre = features[:, 1:].mean(axis=0)
    spread = features[:, 1:].std(axis=0)
    varies = spread > EPS
    scale = np.where(varies, spread, 1.0)
    columns = np.where(varies, (features[:, 1:] - centre) / scale, 0.0)
    design = np.column_stack([np.ones(len(features)), columns])

    beta = np.zeros(design.shape[1])
    beta[0] = start
    penalty = RIDGE * weights.sum() * np.eye(len(beta))
    penalty[0, 0] = 0.0
    penalty += EPS * np.eye(len(beta))
    for _ in range(iterations):
        eta = np.clip(design @ beta, -30.0, 30.0)
        mean = inverse_link(eta)
        slope = np.maximum(variance(mean), EPS)
        working = eta + (target - mean) / slope
        weighted = design * (weights * slope)[:, None]
        updated = np.linalg.solve(design.T @ weighted + penalty, weighted.T @ working)
        converged = bool(np.abs(updated - beta).max() < 1e-8)
        beta = updated
        if converged:
            break
    coefficients = np.where(varies, beta[1:] / scale, 0.0)
    return np.concatenate([[beta[0] - coefficients @ centre], coefficients])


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
