"""Gradient-boosted trees (scikit-learn HistGradientBoostingRegressor).

Models log-variance with a small, documented hyperparameter grid selected by
validation QLIKE inside each fold (no leakage from test). Internal random early
stopping is disabled for determinism; ``max_iter`` is part of the grid instead.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from vol_forecast.metrics import qlike
from vol_forecast.models.base import (
    VolModel,
    from_model_space,
    prediction_bounds,
    to_model_space,
)

_DEFAULT_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3],
    "max_iter": [300, 600],
}


class GBRTModel(VolModel):
    name = "gbrt"

    def __init__(self, grid: dict | None = None, l2: float = 0.0, seed: int = 0) -> None:
        self.grid = grid or _DEFAULT_GRID
        self.l2 = float(l2)
        self.seed = int(seed)
        self.model: HistGradientBoostingRegressor | None = None
        self.run_info: dict = {}

    def _candidates(self):
        keys = list(self.grid)
        for combo in itertools.product(*(self.grid[k] for k in keys)):
            yield dict(zip(keys, combo, strict=True))

    def _make(self, params: dict) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            max_iter=params["max_iter"],
            l2_regularization=self.l2,
            early_stopping=False,
            random_state=self.seed,
        )

    def fit(self, train, validation, features, target_col, config) -> GBRTModel:
        self._config = config
        self._features = features
        x_train = train[features].to_numpy(dtype=float)
        y_train = to_model_space(train[target_col], config)
        x_val = validation[features].to_numpy(dtype=float)
        y_val_true = validation[target_col].to_numpy(dtype=float)

        best = (np.inf, None, None)
        for params in self._candidates():
            model = self._make(params).fit(x_train, y_train)
            score = qlike(y_val_true, from_model_space(model.predict(x_val), config))
            if score < best[0]:
                best = (score, params, model)
        self.model = best[2]
        self._lo, self._hi = prediction_bounds(train[target_col], config)
        self.run_info = {
            "best_params": best[1],
            "validation_qlike": float(best[0]),
            "seed": self.seed,
            "n_features": len(features),
        }
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        x = df[self._features].to_numpy(dtype=float)
        pred = from_model_space(self.model.predict(x), self._config)
        return np.clip(pred, self._lo, self._hi)
