"""Ridge regression of the value of a fill on the state of the market."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.fill_edge.features import Block

CHUNK = 200_000


@dataclass(frozen=True, slots=True)
class Ridge:
    """``value = intercept + features @ weights``, fitted on standardised features."""

    intercept: float
    weights: np.ndarray

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        value: np.ndarray,
        size: np.ndarray,
        *,
        penalty: float = 2_000.0,
        columns: np.ndarray | None = None,
    ) -> "Ridge":
        """Fit on fills weighted by ``size``. ``columns`` masks the features that may be used."""

        used = np.arange(features.shape[1]) if columns is None else np.flatnonzero(columns)
        total = float(size.sum(dtype=np.float64))
        gram, first = np.zeros((len(used), len(used))), np.zeros(len(used))
        cross = np.zeros(len(used))
        for i in range(0, len(value), CHUNK):  # in chunks, to spare memory
            x = features[i : i + CHUNK][:, used].astype(np.float64)
            w = size[i : i + CHUNK].astype(np.float64)
            gram += x.T @ (x * w[:, None])
            first += w @ x
            cross += x.T @ (w * value[i : i + CHUNK])
        mean = first / total
        average = float(np.dot(size.astype(np.float64), value.astype(np.float64)) / total)
        covariance = gram - total * np.outer(mean, mean)
        scale = np.sqrt(np.maximum(np.diag(covariance) / total, 1e-12))
        standard = covariance / np.outer(scale, scale) + penalty * np.eye(len(used))
        slope = np.linalg.solve(standard, (cross - total * mean * average) / scale) / scale
        weights = np.zeros(features.shape[1])
        weights[used] = slope
        return cls(intercept=average - float(mean @ slope), weights=weights)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.intercept + features @ self.weights

    def predict_both_sides(self, block: Block) -> tuple[np.ndarray, np.ndarray]:
        """Values of a fill at the bid and at the ask, without building the features twice."""

        ends = np.cumsum([block.signed.shape[1], block.common.shape[1], block.bid.shape[1]])
        signed, common, own, opposite = np.split(self.weights.astype(np.float32), ends)
        direction = block.signed @ signed
        level = self.intercept + block.common @ common
        return (
            level + direction + block.bid @ own + block.ask @ opposite,
            level - direction + block.ask @ own + block.bid @ opposite,
        )
