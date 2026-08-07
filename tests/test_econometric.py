"""Phase 11: GARCH/EGARCH benchmarks and the ensemble column."""

from __future__ import annotations

import numpy as np
import pytest

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.targets import add_targets, drop_rows_without_target, resolve_target_column

pytest.importorskip("arch")

from vol_forecast.backtest import walk_forward_predict  # noqa: E402
from vol_forecast.models.econometric import EGARCHModel, GARCHModel  # noqa: E402

CONFIG = {
    "target": {"primary": "garman_klass", "space": "log_variance", "positive_floor": 1e-12},
    "project": {"random_seed": 0},
    "models": {
        "enabled": ["persistence", "ridge", "garch", "egarch"],
        "ensemble": {"members": ["ridge", "garch"]},
    },
    "splits": {
        "expanding": {
            "train_start": "2015-01-01",
            "eval_start": "2018-06-01",
            "eval_end": "2019-12-31",
            "validation_months": 6,
            "test_months": 3,
            "step_months": 3,
        }
    },
}


def _split():
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=500, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    feats = feature_columns(df)
    tgt = resolve_target_column(CONFIG)
    clean = drop_rows_without_target(
        df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats), tgt
    )
    dates = sorted(clean.index.get_level_values("Date").unique())
    d = clean.index.get_level_values("Date")
    tr = clean[d <= dates[int(len(dates) * 0.6)]]
    va = clean[(d > dates[int(len(dates) * 0.6)]) & (d <= dates[int(len(dates) * 0.75)])]
    te = clean[d > dates[int(len(dates) * 0.75)]]
    return tr, va, te, feats, tgt


@pytest.mark.parametrize("Model", [GARCHModel, EGARCHModel])
def test_arch_models_predict_positive_finite(Model):
    tr, va, te, feats, tgt = _split()
    m = Model(seed=0).fit(tr, va, feats, tgt, CONFIG)
    pred = m.predict(te, feats)
    assert pred.shape[0] == len(te)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_walk_forward_adds_ensemble_column():
    panel = make_synthetic_panel(tickers=("SPY", "XLF", "XLE"), periods=1400, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    feats = feature_columns(df)
    tgt = resolve_target_column(CONFIG)
    clean = drop_rows_without_target(
        df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats), tgt
    )
    preds = walk_forward_predict(clean, feats, tgt, CONFIG)
    assert "ensemble" in preds.columns
    assert np.all(preds["ensemble"] > 0)
    # ensemble is the geometric mean of its members
    gm = np.exp(np.log(preds[["ridge", "garch"]].clip(lower=1e-12)).mean(axis=1))
    assert np.allclose(preds["ensemble"], gm)
