import numpy as np
import pandas as pd

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import add_features, assert_no_future_feature_leakage, feature_columns
from vol_forecast.targets import add_targets, garman_klass_variance

CFG = {"features": {}}  # exercise defaults (spec windows)


def _featured(periods=180, tickers=("SPY", "XLF", "XLE")):
    return add_features(add_targets(make_synthetic_panel(tickers=tickers, periods=periods)), CFG)


def test_feature_columns_are_numeric_and_exclude_targets():
    df = _featured(periods=90)
    cols = feature_columns(df)
    assert "target_parkinson_next" not in cols
    assert "target_abs_return_next" not in cols
    assert "rolling_vol_21" in cols
    assert all(np.issubdtype(df[col].dtype, np.number) for col in cols)


def test_spec_feature_families_are_present():
    df = _featured(periods=120)
    cols = set(df.columns)
    for expected in [
        "log_return_21",
        "abs_return_1",
        "squared_return_1",
        "rolling_vol_63",
        "har_daily",
        "har_weekly",
        "har_monthly",
        "gk_hv_21",
        "parkinson_hv_63",
        "beta_spy_63",
        "corr_spy_63",
        "median_market_return",
        "relative_to_median",
        "vol_quantile_252",
        "trend_state",
        "day_of_week",
        "is_month_end",
        "dollar_volume_change_1",
    ]:
        assert expected in cols, expected


def test_spy_market_features_are_joined_by_date():
    df = _featured(periods=90)
    date = df.index.get_level_values("Date").unique()[30]
    spy_return = df.loc[(date, "SPY"), "log_return_1"]
    xlf_market = df.loc[(date, "XLF"), "market_return_spy"]
    assert np.isclose(spy_return, xlf_market, equal_nan=True)


def test_returns_match_hand_computation():
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=60)
    df = add_features(add_targets(panel), CFG)
    spy_close = panel.xs("SPY", level="Ticker")["Adj Close"]
    r1 = np.log(spy_close).diff()
    got = df.xs("SPY", level="Ticker")["log_return_1"]
    assert np.allclose(got.dropna(), r1.dropna())
    assert np.allclose(df.xs("SPY", level="Ticker")["squared_return_1"].dropna(), (r1**2).dropna())


def test_har_weekly_and_monthly_are_trailing_means_of_daily_gk():
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=80)
    df = add_features(add_targets(panel), CFG)
    spy = panel.xs("SPY", level="Ticker")
    gk = garman_klass_variance(spy["Open"], spy["High"], spy["Low"], spy["Close"])
    weekly = gk.rolling(5, min_periods=5).mean()
    monthly = gk.rolling(22, min_periods=22).mean()
    got = df.xs("SPY", level="Ticker")
    assert np.allclose(got["har_daily"].dropna(), gk.dropna())
    assert np.allclose(got["har_weekly"].dropna(), weekly.dropna())
    assert np.allclose(got["har_monthly"].dropna(), monthly.dropna())


def test_beta_to_spy_is_one_for_spy_itself():
    df = _featured(periods=200)
    spy_beta = df.xs("SPY", level="Ticker")["beta_spy_63"].dropna()
    spy_corr = df.xs("SPY", level="Ticker")["corr_spy_63"].dropna()
    assert np.allclose(spy_beta, 1.0, atol=1e-8)
    assert np.allclose(spy_corr, 1.0, atol=1e-8)


def test_median_market_return_is_cross_sectional_median():
    df = _featured(periods=90, tickers=("SPY", "XLF", "XLE", "XLK"))
    date = df.index.get_level_values("Date").unique()[40]
    day = df.xs(date, level="Date")
    assert np.isclose(day["median_market_return"].iloc[0], day["log_return_1"].median())


def test_calendar_controls_match_the_index():
    df = _featured(periods=60)
    spy = df.xs("SPY", level="Ticker")
    dates = spy.index
    assert np.allclose(spy["day_of_week"], dates.dayofweek)
    assert np.allclose(spy["is_month_end"], dates.is_month_end.astype(float))


def test_warmup_rows_are_nan_not_filled():
    df = _featured(periods=120)
    spy = df.xs("SPY", level="Ticker")
    # 63-day rolling vol must be NaN on the first row (no fill).
    assert pd.isna(spy["rolling_vol_63"].iloc[0])
    assert pd.isna(spy["har_monthly"].iloc[0])


def test_no_future_feature_leakage_over_full_feature_set():
    panel = add_targets(make_synthetic_panel(tickers=("SPY", "XLF", "XLE"), periods=150))
    # Uses default (spec) feature config; raises if any feature at t moved.
    assert_no_future_feature_leakage(panel, CFG, ticker="XLF", date_position=90)
