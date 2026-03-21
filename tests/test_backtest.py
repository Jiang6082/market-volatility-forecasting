"""Phase 6 walk-forward backtest loop (synthetic, in-memory)."""

from __future__ import annotations

import numpy as np

from vol_forecast.backtest import walk_forward_predict
from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.metrics import all_metrics
from vol_forecast.targets import add_targets, drop_rows_without_target, resolve_target_column

CONFIG = {
    "target": {"primary": "garman_klass", "space": "log_variance", "positive_floor": 1e-12},
    "models": {"enabled": ["persistence", "rolling_mean", "har_ols", "ridge"]},
    "splits": {
        "expanding": {
            "train_start": "2015-01-01",
            "eval_start": "2018-06-01",
            "eval_end": "2020-12-31",
            "validation_months": 6,
            "test_months": 3,
            "step_months": 3,
        }
    },
}


def _frame():
    panel = make_synthetic_panel(tickers=("SPY", "XLF", "XLE"), periods=1600, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    feats = feature_columns(df)
    tgt = resolve_target_column(CONFIG)
    clean = drop_rows_without_target(
        df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats), tgt
    )
    return clean, feats, tgt


def test_walk_forward_predictions_are_positive_and_complete():
    clean, feats, tgt = _frame()
    preds = walk_forward_predict(clean, feats, tgt, CONFIG)
    for name in ["persistence", "rolling_mean", "har_ols", "ridge"]:
        assert name in preds.columns
        assert np.all(np.isfinite(preds[name]))
        assert np.all(preds[name] > 0)
    assert {"y_true", "regime_vol", "fold_id", "year"}.issubset(preds.columns)
    assert len(preds) > 0


def test_models_are_finite_and_rankable_by_qlike():
    clean, feats, tgt = _frame()
    preds = walk_forward_predict(clean, feats, tgt, CONFIG)
    scores = {
        name: all_metrics(preds["y_true"], preds[name])["QLIKE"]
        for name in ["persistence", "rolling_mean", "har_ols", "ridge"]
    }
    assert all(np.isfinite(v) for v in scores.values())
