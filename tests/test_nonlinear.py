"""Phase 7 nonlinear models: GBRT + PyTorch MLP (deterministic smoke tests)."""

from __future__ import annotations

import numpy as np
import pytest

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.models import build_models
from vol_forecast.models.boosting import GBRTModel
from vol_forecast.models.mlp import MLPModel
from vol_forecast.targets import add_targets, drop_rows_without_target, resolve_target_column

torch = pytest.importorskip("torch")

CONFIG = {
    "target": {"primary": "garman_klass", "space": "log_variance", "positive_floor": 1e-12},
    "project": {"random_seed": 0},
    "models": {
        "enabled": ["gbrt", "mlp"],
        "gbrt": {"grid": {"learning_rate": [0.1], "max_depth": [2], "max_iter": [50]}},
        "mlp": {
            "hidden_layers": [8],
            "max_epochs": 25,
            "patience": 6,
            "batch_size": 64,
            "seed": 0,
        },
    },
}


def _split():
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=320, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    feats = feature_columns(df)
    tgt = resolve_target_column(CONFIG)
    clean = drop_rows_without_target(
        df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats), tgt
    )
    dates = sorted(clean.index.get_level_values("Date").unique())
    d = clean.index.get_level_values("Date")
    tr = clean[d <= dates[int(len(dates) * 0.6)]]
    va = clean[(d > dates[int(len(dates) * 0.6)]) & (d <= dates[int(len(dates) * 0.8)])]
    te = clean[d > dates[int(len(dates) * 0.8)]]
    return tr, va, te, feats, tgt


def test_gbrt_predicts_positive_and_logs_run_info():
    tr, va, te, feats, tgt = _split()
    m = GBRTModel(grid={"learning_rate": [0.1], "max_depth": [2], "max_iter": [50]}, seed=0)
    m.fit(tr, va, feats, tgt, CONFIG)
    pred = m.predict(te, feats)
    assert pred.shape[0] == len(te)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    assert "best_params" in m.run_info and "validation_qlike" in m.run_info


def test_gbrt_save_load_roundtrip(tmp_path):
    tr, va, te, feats, tgt = _split()
    m = GBRTModel(grid={"learning_rate": [0.1], "max_depth": [2], "max_iter": [50]}, seed=0)
    m.fit(tr, va, feats, tgt, CONFIG)
    before = m.predict(te, feats)
    p = tmp_path / "gbrt.joblib"
    m.save(p)
    after = GBRTModel.load(p).predict(te, feats)
    assert np.allclose(before, after)


def test_mlp_is_deterministic_across_identical_seeds():
    tr, va, te, feats, tgt = _split()
    params = CONFIG["models"]["mlp"]
    a = MLPModel(params=params, seed=0).fit(tr, va, feats, tgt, CONFIG).predict(te, feats)
    b = MLPModel(params=params, seed=0).fit(tr, va, feats, tgt, CONFIG).predict(te, feats)
    assert np.allclose(a, b)
    assert np.all(np.isfinite(a)) and np.all(a > 0)


def test_mlp_early_stopping_and_save_load(tmp_path):
    tr, va, te, feats, tgt = _split()
    m = MLPModel(params=CONFIG["models"]["mlp"], seed=0).fit(tr, va, feats, tgt, CONFIG)
    assert m.run_info["best_epoch"] >= 0
    before = m.predict(te, feats)
    p = tmp_path / "mlp.joblib"
    m.save(p)
    after = MLPModel.load(p).predict(te, feats)
    assert np.allclose(before, after)


def test_registry_includes_gbrt_and_mlp():
    names = [n for n, _ in build_models(CONFIG)]
    assert names == ["gbrt", "mlp"]
