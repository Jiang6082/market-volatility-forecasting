"""Tests for the expanding-window walk-forward protocol and fold-local scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.splits import (
    expanding_walk_forward_splits,
    fit_fold_preprocessor,
    fold_audit_table,
)
from vol_forecast.targets import add_targets

CONFIG = {
    "splits": {
        "expanding": {
            "train_start": "2015-01-01",
            "eval_start": "2019-01-01",
            "eval_end": "2021-12-31",
            "validation_months": 6,
            "test_months": 3,
            "step_months": 3,
            "embargo_days": 0,
        }
    }
}


def _model_frame(periods=1500):
    # ~6 years of business days starting 2015 so eval 2019-2021 is populated.
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=periods, start="2015-01-01")
    df = add_features(add_targets(panel), {"features": {}})
    cols = feature_columns(df)
    return df.dropna(subset=["target_gk_var_next", *cols]), cols


def test_folds_are_chronological_and_non_overlapping():
    df, _ = _model_frame()
    folds = expanding_walk_forward_splits(df, CONFIG)
    assert len(folds) >= 3
    prev_test_end = None
    for fold in folds:
        tr = fold.train.index.get_level_values("Date")
        va = fold.validation.index.get_level_values("Date")
        te = fold.test.index.get_level_values("Date")
        assert tr.max() < va.min() < va.max() < te.min()
        # train never includes the test period
        assert tr.max() < te.min()
        if prev_test_end is not None:
            assert te.min() > prev_test_end  # contiguous, non-overlapping tests
        prev_test_end = te.max()


def test_training_window_is_expanding_not_rolling():
    df, _ = _model_frame()
    folds = expanding_walk_forward_splits(df, CONFIG)
    train_starts = {f.boundaries["train_start"] for f in folds}
    train_ends = [f.boundaries["train_end"] for f in folds]
    n_trains = [len(f.train) for f in folds]
    assert len(train_starts) == 1  # same anchored start every fold
    assert train_ends == sorted(train_ends)  # train end advances
    assert n_trains == sorted(n_trains) and n_trains[-1] > n_trains[0]  # grows


def test_fold_generation_is_deterministic():
    df, _ = _model_frame()
    a = fold_audit_table(expanding_walk_forward_splits(df, CONFIG))
    b = fold_audit_table(expanding_walk_forward_splits(df, CONFIG))
    pd.testing.assert_frame_equal(a, b)


def test_audit_table_has_boundaries_and_counts():
    df, _ = _model_frame()
    audit = fold_audit_table(expanding_walk_forward_splits(df, CONFIG))
    for col in [
        "fold_id",
        "train_start",
        "train_end",
        "n_train",
        "validation_start",
        "validation_end",
        "n_validation",
        "test_start",
        "test_end",
        "n_test",
    ]:
        assert col in audit.columns
    assert (audit["n_train"] > 0).all()
    assert (audit["n_test"] > 0).all()


def test_no_eval_before_eval_start():
    df, _ = _model_frame()
    folds = expanding_walk_forward_splits(df, CONFIG)
    eval_start = pd.Timestamp("2019-01-01")
    for fold in folds:
        assert fold.test.index.get_level_values("Date").min() >= eval_start


def test_preprocessor_is_fit_on_training_slice_only():
    df, cols = _model_frame()
    fold = expanding_walk_forward_splits(df, CONFIG)[0]
    pre, transformed = fit_fold_preprocessor(fold, cols)

    scaler = pre.named_steps["scale"]
    imputer = pre.named_steps["impute"]
    # Scaler statistics must equal those of the imputed TRAIN features, and must
    # NOT equal statistics computed on the full (train+val+test) data.
    train_imputed = imputer.transform(fold.train[cols])
    assert np.allclose(scaler.mean_, train_imputed.mean(axis=0), atol=1e-8)

    full = pd.concat([fold.train, fold.validation, fold.test])[cols]
    full_imputed = imputer.transform(full)
    assert not np.allclose(scaler.mean_, full_imputed.mean(axis=0))

    # Transformed train is standardized (~zero mean, unit std).
    assert np.allclose(transformed["train"].mean(axis=0), 0.0, atol=1e-8)
    assert transformed["validation"].shape[1] == len(cols)


def test_test_windows_never_intersect_training_dates():
    df, _ = _model_frame()
    for fold in expanding_walk_forward_splits(df, CONFIG):
        train_dates = set(fold.train.index.get_level_values("Date"))
        test_dates = set(fold.test.index.get_level_values("Date"))
        assert train_dates.isdisjoint(test_dates)


def test_empty_when_eval_window_out_of_range():
    df, _ = _model_frame()
    cfg = {"splits": {"expanding": {**CONFIG["splits"]["expanding"], "eval_start": "2099-01-01"}}}
    assert expanding_walk_forward_splits(df, cfg) == []
