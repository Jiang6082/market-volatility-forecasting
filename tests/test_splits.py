from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.splits import chronological_split, walk_forward_folds
from vol_forecast.targets import add_targets, resolve_target_column


def _model_frame():
    df = add_features(add_targets(make_synthetic_panel(periods=180)), {"features": {}})
    cols = feature_columns(df)
    tgt = resolve_target_column({"target": {"primary": "garman_klass"}})
    return df.dropna(subset=[tgt, *cols])


def test_chronological_split_orders_periods():
    df = _model_frame()
    dates = sorted(df.index.get_level_values("Date").unique())
    train_end_idx = int(len(dates) * 0.45)
    val_end_idx = int(len(dates) * 0.70)
    test_end_idx = int(len(dates) * 0.90)
    cfg = {
        "train_end": dates[train_end_idx],
        "validation_start": dates[train_end_idx + 1],
        "validation_end": dates[val_end_idx],
        "test_start": dates[val_end_idx + 1],
        "test_end": dates[test_end_idx],
    }
    split = chronological_split(df, cfg)
    assert (
        split.train.index.get_level_values("Date").max()
        < split.validation.index.get_level_values("Date").min()
    )
    assert (
        split.validation.index.get_level_values("Date").max()
        < split.test.index.get_level_values("Date").min()
    )


def test_walk_forward_folds_have_test_rows():
    df = _model_frame()
    cfg = {
        "walk_forward": {
            "train_years": 0,
            "validation_months": 1,
            "test_months": 1,
            "step_months": 1,
        }
    }
    folds = walk_forward_folds(df, cfg)
    assert all(len(fold.test) > 0 for fold in folds)
