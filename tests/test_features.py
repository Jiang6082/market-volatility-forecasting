import numpy as np

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.targets import add_targets


def test_feature_columns_are_numeric_and_exclude_targets():
    df = add_features(add_targets(make_synthetic_panel(periods=90)), {"features": {}})
    cols = feature_columns(df)
    assert "target_parkinson_next" not in cols
    assert "target_abs_return_next" not in cols
    assert "rolling_vol_20" in cols
    assert all(np.issubdtype(df[col].dtype, np.number) for col in cols)


def test_spy_market_features_are_joined_by_date():
    df = add_features(add_targets(make_synthetic_panel(periods=90)), {"features": {}})
    date = df.index.get_level_values("Date").unique()[30]
    spy_return = df.loc[(date, "SPY"), "log_return_1"]
    xlf_market = df.loc[(date, "XLF"), "market_return_spy"]
    assert np.isclose(spy_return, xlf_market, equal_nan=True)
