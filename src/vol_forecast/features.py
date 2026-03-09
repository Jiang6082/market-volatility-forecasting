from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    "recent_volatility": [
        "realized_parkinson",
        "hl_range",
        "rolling_vol_5",
        "rolling_vol_10",
        "rolling_vol_20",
        "rolling_vol_60",
        "downside_vol_5",
        "downside_vol_10",
        "downside_vol_20",
        "downside_vol_60",
        "ewma_vol_20",
        "ewma_vol_60",
        "rolling_hl_range_5",
        "rolling_hl_range_10",
        "rolling_hl_range_20",
        "rolling_hl_range_60",
        "vol_of_vol_20",
        "vol_term_slope_5_20",
        "vol_term_slope_20_60",
    ],
    "returns": [
        "log_return_1",
        "log_return_2",
        "log_return_5",
        "log_return_10",
        "log_return_20",
        "rolling_mean_return_5",
        "rolling_mean_return_10",
        "rolling_mean_return_20",
        "rolling_mean_return_60",
        "ma_gap_5",
        "ma_gap_10",
        "ma_gap_20",
        "ma_gap_60",
        "intraday_return",
        "overnight_return",
        "rolling_drawdown_60",
        "cross_sectional_return_rank",
    ],
    "volume": [
        "volume_zscore_5",
        "volume_zscore_10",
        "volume_zscore_20",
        "volume_zscore_60",
        "rolling_turnover_5",
        "rolling_turnover_10",
        "rolling_turnover_20",
        "rolling_turnover_60",
        "volume_change_1",
    ],
    "market_regime": ["market_regime_high_vol"],
    "cross_asset_market": ["market_return_spy", "market_rolling_vol_spy", "sector_relative_return"],
}


def _safe_zscore(value: pd.Series, window: int) -> pd.Series:
    mean = value.rolling(window, min_periods=window).mean()
    std = value.rolling(window, min_periods=window).std(ddof=0)
    return (value - mean) / std.replace(0, np.nan)


def _per_ticker_features(group: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = group.droplevel("Ticker").copy()
    adjusted_close = g["Adj Close"]
    raw_close = g["Close"]
    close = adjusted_close
    log_close = np.log(close)
    g["log_return_1"] = log_close.diff()
    g["intraday_return"] = np.log(g["Close"] / g["Open"])
    g["overnight_return"] = np.log(g["Open"] / g["Close"].shift(1))

    for lag in cfg.get("return_lags", [1, 2, 5, 10, 20]):
        g[f"log_return_{lag}"] = log_close.diff(lag)

    hl_range = np.log(g["High"] / g["Low"])
    g["hl_range"] = hl_range
    dollar_volume = g["Close"] * g["Volume"]
    g["volume_change_1"] = np.log(g["Volume"].replace(0, np.nan)).diff()

    for window in cfg.get("rolling_windows", [5, 10, 20, 60]):
        g[f"rolling_vol_{window}"] = g["log_return_1"].rolling(window, min_periods=window).std()
        downside = g["log_return_1"].where(g["log_return_1"] < 0, 0.0)
        g[f"downside_vol_{window}"] = downside.rolling(window, min_periods=window).std()
        g[f"rolling_mean_return_{window}"] = (
            g["log_return_1"].rolling(window, min_periods=window).mean()
        )
        g[f"rolling_hl_range_{window}"] = hl_range.rolling(window, min_periods=window).mean()
        g[f"volume_zscore_{window}"] = _safe_zscore(g["Volume"], window)
        g[f"rolling_turnover_{window}"] = np.log(
            dollar_volume.rolling(window, min_periods=window).mean()
        )

    for window in cfg.get("moving_average_windows", [5, 10, 20, 60]):
        ma = close.rolling(window, min_periods=window).mean()
        g[f"ma_gap_{window}"] = close / ma - 1.0

    trailing_peak = raw_close.rolling(60, min_periods=20).max()
    g["rolling_drawdown_60"] = raw_close / trailing_peak - 1.0

    for span in cfg.get("ewma_spans", [20, 60]):
        variance = g["log_return_1"].pow(2).ewm(span=span, adjust=False, min_periods=span).mean()
        g[f"ewma_vol_{span}"] = np.sqrt(variance)

    base_vol = g["rolling_vol_5"] if "rolling_vol_5" in g else g["log_return_1"].rolling(5).std()
    for window in cfg.get("vol_of_vol_windows", [20]):
        g[f"vol_of_vol_{window}"] = base_vol.rolling(window, min_periods=window).std()

    if {"rolling_vol_5", "rolling_vol_20"}.issubset(g.columns):
        g["vol_term_slope_5_20"] = g["rolling_vol_5"] - g["rolling_vol_20"]
    if {"rolling_vol_20", "rolling_vol_60"}.issubset(g.columns):
        g["vol_term_slope_20_60"] = g["rolling_vol_20"] - g["rolling_vol_60"]

    g["Ticker"] = group.index.get_level_values("Ticker")[0]
    return g.reset_index().set_index(["Date", "Ticker"])


def add_features(panel_with_targets: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = (config or {}).get("features", config or {})
    df = panel_with_targets.copy().sort_index()
    pieces = [
        _per_ticker_features(group, cfg) for _, group in df.groupby(level="Ticker", sort=False)
    ]
    out = pd.concat(pieces).sort_index()

    if "SPY" not in out.index.get_level_values("Ticker"):
        raise ValueError("SPY is required to construct market features")

    spy = out.xs("SPY", level="Ticker").sort_index()
    market_return = spy["log_return_1"]
    market_vol = spy.get("rolling_vol_20", spy["log_return_1"].rolling(20, min_periods=20).std())
    regime_window = int(cfg.get("regime_window", 252))
    trailing_threshold = market_vol.rolling(regime_window, min_periods=20).median()
    regime = (market_vol > trailing_threshold).astype(float)

    dates = out.index.get_level_values("Date")
    out["market_return_spy"] = dates.map(market_return)
    out["market_rolling_vol_spy"] = dates.map(market_vol)
    out["market_regime_high_vol"] = dates.map(regime)
    out["sector_relative_return"] = out["log_return_1"] - out["market_return_spy"]
    out["cross_sectional_return_rank"] = out.groupby(level="Date")["log_return_1"].rank(pct=True)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
    return [
        col
        for col in df.columns
        # Any next-day label column (``target_*``) is a forecast target, never a
        # feature; excluding by prefix keeps new targets from leaking in.
        if col not in excluded
        and not col.startswith("target_")
        and pd.api.types.is_numeric_dtype(df[col])
    ]


def assert_no_future_feature_leakage(
    panel_with_targets: pd.DataFrame,
    config: dict | None = None,
    ticker: str = "SPY",
    date_position: int = 30,
) -> None:
    """Mutate future prices and verify features at an earlier row are unchanged."""
    base = add_features(panel_with_targets, config)
    dates = base.xs(ticker, level="Ticker").index
    if len(dates) <= date_position + 5:
        raise ValueError("Not enough rows for leakage check")
    check_date = dates[date_position]
    future_dates = dates[date_position + 1 :]

    mutated = panel_with_targets.copy()
    idx = pd.MultiIndex.from_product([future_dates, [ticker]], names=["Date", "Ticker"])
    existing = mutated.index.intersection(idx)
    mutated.loc[existing, ["High", "Low", "Close", "Adj Close", "Volume"]] *= 10.0
    changed = add_features(mutated, config)

    cols = feature_columns(base)
    before = base.loc[(check_date, ticker), cols]
    after = changed.loc[(check_date, ticker), cols]
    if not before.fillna(-999999.0).equals(after.fillna(-999999.0)):
        different = before.index[~np.isclose(before.fillna(-999999.0), after.fillna(-999999.0))]
        raise AssertionError(f"Future-data leakage detected in features: {list(different)}")
