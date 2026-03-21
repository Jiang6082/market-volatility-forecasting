"""Naive baselines: previous-day persistence and rolling historical mean.

Both forecast next-day variance from realized daily variance already present in
the feature frame (``har_daily`` is the current-day Garman-Klass variance;
``har_weekly`` / ``har_monthly`` are its trailing 5- / 22-day means). They carry
no learned parameters, so ``fit`` only records the positivity floor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.models.base import VolModel, positive_floor


class PersistenceBaseline(VolModel):
    """Forecast tomorrow's variance as today's realized (Garman-Klass) variance."""

    name = "persistence"

    def __init__(self, source_col: str = "har_daily") -> None:
        self.source_col = source_col
        self.floor = 1e-12

    def fit(self, train, validation, features, target_col, config) -> PersistenceBaseline:
        self.floor = positive_floor(config)
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        return np.clip(df[self.source_col].to_numpy(dtype=float), self.floor, None)


class RollingMeanBaseline(VolModel):
    """Forecast tomorrow's variance as a trailing mean of daily realized variance.

    Uses a precomputed trailing-mean feature (default ``har_monthly`` = 22-day
    mean of daily Garman-Klass variance), so it stays leakage-safe on the test
    slice without recomputing history.
    """

    name = "rolling_mean"

    def __init__(self, source_col: str = "har_monthly") -> None:
        self.source_col = source_col
        self.floor = 1e-12

    def fit(self, train, validation, features, target_col, config) -> RollingMeanBaseline:
        self.floor = positive_floor(config)
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        return np.clip(df[self.source_col].to_numpy(dtype=float), self.floor, None)
