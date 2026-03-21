"""Phase 6 models: shared interface, positivity, save/load, registry."""

from __future__ import annotations

import numpy as np

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.models import build_models
from vol_forecast.models.base import from_model_space, to_model_space
from vol_forecast.targets import add_targets, drop_rows_without_target, resolve_target_column

CONFIG = {
    "target": {"primary": "garman_klass", "space": "log_variance", "positive_floor": 1e-12},
    "models": {"enabled": ["persistence", "rolling_mean", "har_ols", "ridge"]},
}


def _frame():
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=260, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    feats = feature_columns(df)
    tgt = resolve_target_column(CONFIG)
    clean = drop_rows_without_target(
        df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats), tgt
    )
    n = len(clean)
    dates = sorted(clean.index.get_level_values("Date").unique())
    tr = clean[clean.index.get_level_values("Date") <= dates[int(len(dates) * 0.6)]]
    va = clean[
        (clean.index.get_level_values("Date") > dates[int(len(dates) * 0.6)])
        & (clean.index.get_level_values("Date") <= dates[int(len(dates) * 0.8)])
    ]
    te = clean[clean.index.get_level_values("Date") > dates[int(len(dates) * 0.8)]]
    assert min(len(tr), len(va), len(te)) > 0 and n > 0
    return tr, va, te, feats, tgt


def test_log_variance_transform_roundtrip():
    y = np.array([1e-6, 1e-4, 0.01, 0.1])
    back = from_model_space(to_model_space(y, CONFIG), CONFIG)
    assert np.allclose(back, y)


def test_all_models_predict_positive_finite_one_per_row():
    tr, va, te, feats, tgt = _frame()
    for name, model in build_models(CONFIG):
        model.fit(tr, va, feats, tgt, CONFIG)
        pred = model.predict(te, feats)
        assert pred.shape[0] == len(te), name
        assert np.all(np.isfinite(pred)), name
        assert np.all(pred > 0), name  # positivity guarantee


def test_save_and_load_roundtrip(tmp_path):
    tr, va, te, feats, tgt = _frame()
    for name, model in build_models(CONFIG):
        model.fit(tr, va, feats, tgt, CONFIG)
        before = model.predict(te, feats)
        p = tmp_path / f"{name}.joblib"
        model.save(p)
        reloaded = type(model).load(p)
        after = reloaded.predict(te, feats)
        assert np.allclose(before, after), name


def test_persistence_equals_current_day_gk_variance():
    tr, va, te, feats, tgt = _frame()
    _, model = build_models(CONFIG)[0]  # persistence
    model.fit(tr, va, feats, tgt, CONFIG)
    pred = model.predict(te, feats)
    assert np.allclose(pred, np.clip(te["har_daily"].to_numpy(float), 1e-12, None))


def test_registry_skips_unregistered_models():
    cfg = {**CONFIG, "models": {"enabled": ["persistence", "gbrt", "mlp", "ridge"]}}
    names = [n for n, _ in build_models(cfg)]
    assert names == ["persistence", "ridge"]  # gbrt/mlp not registered until Phase 7
