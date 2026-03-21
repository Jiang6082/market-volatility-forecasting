"""Econometric / linear models: HAR-OLS and Ridge.

Both model the target in log-variance space (see ``base``); predictions are
exponentiated back to a strictly-positive variance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from vol_forecast.metrics import qlike
from vol_forecast.models.base import (
    VolModel,
    from_model_space,
    positive_floor,
    prediction_cap,
    to_model_space,
)
from vol_forecast.splits import make_preprocessor

_HAR_COMPONENTS = ["har_daily", "har_weekly", "har_monthly"]


class HARModel(VolModel):
    """Heterogeneous AutoRegressive model: log-variance on log HAR components."""

    name = "har_ols"

    def __init__(self, components: list[str] | None = None) -> None:
        self.components = components or _HAR_COMPONENTS
        self.model = LinearRegression()
        self.floor = 1e-12

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.components].to_numpy(dtype=float)
        return np.log(np.clip(x, self.floor, None))

    def fit(self, train, validation, features, target_col, config) -> HARModel:
        self.floor = positive_floor(config)
        x = self._design(train)
        y = to_model_space(train[target_col], config)
        mask = np.isfinite(x).all(axis=1) & np.isfinite(y)
        self.model.fit(x[mask], y[mask])
        self._config = config
        self._cap = prediction_cap(train[target_col], config)
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        x = np.nan_to_num(self._design(df), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(from_model_space(self.model.predict(x), self._config), self.floor, self._cap)


class RidgeModel(VolModel):
    """Ridge regression on the full standardized feature matrix.

    The L2 penalty ``alpha`` is chosen from a small grid by validation QLIKE;
    the preprocessing pipeline (impute + standardize) is fit on training only.
    """

    name = "ridge"

    def __init__(self, alphas: list[float] | None = None) -> None:
        self.alphas = alphas or [0.01, 0.1, 1.0, 10.0, 100.0]
        self.pre = make_preprocessor()
        self.model: Ridge | None = None
        self.best_alpha: float | None = None

    def fit(self, train, validation, features, target_col, config) -> RidgeModel:
        self._config = config
        self._features = features
        x_train = self.pre.fit_transform(train[features])
        y_train = to_model_space(train[target_col], config)
        x_val = self.pre.transform(validation[features])
        y_val_true = validation[target_col].to_numpy(dtype=float)

        best = (np.inf, self.alphas[0])
        for alpha in self.alphas:
            model = Ridge(alpha=alpha)
            model.fit(x_train, y_train)
            pred_val = from_model_space(model.predict(x_val), config)
            score = qlike(y_val_true, pred_val)
            if score < best[0]:
                best = (score, alpha)
        self.best_alpha = best[1]
        self.model = Ridge(alpha=self.best_alpha)
        self.model.fit(x_train, y_train)
        self._floor = positive_floor(config)
        self._cap = prediction_cap(train[target_col], config)
        return self

    def predict(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        x = self.pre.transform(df[self._features])
        pred = from_model_space(self.model.predict(x), self._config)
        return np.clip(pred, self._floor, self._cap)
