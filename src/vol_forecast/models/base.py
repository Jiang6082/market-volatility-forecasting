"""Shared model interface and the target-space transform.

Every model implements ``fit / predict / save / load`` and receives the same
fold-specific data (train/validation DataFrames, the feature list, the target
column, and the config). ``predict`` always returns a strictly-positive
variance forecast in the original scale.

Positivity is guaranteed by modelling in **log-variance** space and applying a
safe exponential inverse (``space: log_variance``), or by an explicit positive
clipping floor (``space: variance``). The choice is config-driven and tested.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def target_space(config: dict) -> str:
    return str(config.get("target", {}).get("space", "log_variance"))


def positive_floor(config: dict) -> float:
    return float(config.get("target", {}).get("positive_floor", 1e-12))


def to_model_space(y, config: dict) -> np.ndarray:
    """Map a positive variance target into the modelling space."""
    y = np.asarray(y, dtype=float)
    floor = positive_floor(config)
    if target_space(config) == "log_variance":
        return np.log(np.clip(y, floor, None))
    return y


def from_model_space(pred, config: dict) -> np.ndarray:
    """Invert :func:`to_model_space`, guaranteeing a positive variance."""
    pred = np.asarray(pred, dtype=float)
    floor = positive_floor(config)
    if target_space(config) == "log_variance":
        return np.exp(pred)
    return np.clip(pred, floor, None)


def prediction_cap(train_target, config: dict, factor: float = 50.0) -> float:
    """Upper bound for a variance forecast: ``factor`` x the largest training
    variance. Guards log-variance models against exp() extrapolation producing
    absurd forecasts; the factor is generous so it only clips true outliers.
    """
    train_max = float(np.nanmax(np.asarray(train_target, dtype=float)))
    return max(train_max, positive_floor(config)) * float(factor)


def prediction_bounds(train_target, config: dict, factor: float = 50.0) -> tuple[float, float]:
    """Plausible [lower, upper] variance range: the observed training range
    widened by ``factor`` on each side.

    Applied uniformly to every log-variance model so predictions can never fall
    far outside historically observed variance. The lower bound in particular
    stops a model from emitting a near-zero variance that would make QLIKE
    explode; the factor is generous, so only genuine outliers are clipped.
    """
    y = np.asarray(train_target, dtype=float)
    y = y[np.isfinite(y) & (y > 0)]
    floor = positive_floor(config)
    if y.size == 0:
        return floor, floor * factor
    lower = max(float(y.min()) / float(factor), floor)
    upper = float(y.max()) * float(factor)
    return lower, upper


class VolModel(ABC):
    """Base class for all volatility-forecasting models."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        features: list[str],
        target_col: str,
        config: dict,
    ) -> VolModel:
        """Fit on the training slice (validation may be used for selection)."""

    @abstractmethod
    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        """Return a strictly-positive variance forecast, one per row of ``df``."""

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> VolModel:
        return joblib.load(path)
