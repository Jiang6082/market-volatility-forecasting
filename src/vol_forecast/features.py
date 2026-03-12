"""Deterministic, backward-looking feature engineering.

Every feature at row ``t`` uses information available no later than the close of
``t``. Rolling windows are trailing (``min_periods == window``) so warm-up rows
are NaN and preserved until dataset assembly. Cross-sectional features use only
the contemporaneous cross-section (values dated ``t``), never future rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.targets import garman_klass_variance, parkinson_variance

# Defaults (overridable via config["features"]); aligned to the master-plan spec.
_DEFAULTS = {
    "return_lags": [1, 2, 5, 10, 21],
    "realized_vol_windows": [5, 10, 21, 63],
    "moving_average_windows": [5, 10, 21, 63],
    "volume_windows": [5, 10, 21, 63],
    "hv_windows": [21, 63],
    "ewma_spans": [21, 63],
    "vol_of_vol_windows": [21],
    "har_components": {"daily": 1, "weekly": 5, "monthly": 22},
    "beta_corr_window": 63,
    "regime_window": 252,
    "regime_quantile_window": 252,
    "drawdown_window": 63,
}

FEATURE_GROUPS = {
    "returns": [
        "log_return_1",
        "log_return_2",
        "log_return_5",
        "log_return_10",
        "log_return_21",
        "abs_return_1",
        "squared_return_1",
        "rolling_mean_return_5",
        "rolling_mean_return_10",
        "rolling_mean_return_21",
        "rolling_mean_return_63",
        "ma_gap_5",
        "ma_gap_10",
        "ma_gap_21",
        "ma_gap_63",
        "intraday_return",
        "overnight_return",
        "rolling_drawdown_63",
    ],
    "recent_volatility": [
        "realized_parkinson",
        "hl_range",
        "rolling_vol_5",
        "rolling_vol_10",
        "rolling_vol_21",
        "rolling_vol_63",
        "downside_vol_5",
        "downside_vol_10",
        "downside_vol_21",
        "downside_vol_63",
        "ewma_vol_21",
        "ewma_vol_63",
        "rolling_hl_range_5",
        "rolling_hl_range_10",
        "rolling_hl_range_21",
        "rolling_hl_range_63",
        "vol_of_vol_21",
        "vol_term_slope_5_21",
        "vol_term_slope_21_63",
    ],
    "har": ["har_daily", "har_weekly", "har_monthly"],
    "historical_vol": ["gk_hv_21", "gk_hv_63", "parkinson_hv_21", "parkinson_hv_63"],
    "volume": [
        "volume_zscore_5",
        "volume_zscore_10",
        "volume_zscore_21",
        "volume_zscore_63",
        "rolling_turnover_5",
        "rolling_turnover_10",
        "rolling_turnover_21",
        "rolling_turnover_63",
        "volume_change_1",
        "dollar_volume_change_1",
    ],
    "cross_asset_market": [
        "market_return_spy",
        "market_rolling_vol_spy",
        "sector_relative_return",
        "cross_sectional_return_rank",
        "median_market_return",
        "relative_to_median",
    ],
    "beta_corr": ["beta_spy_63", "corr_spy_63"],
    "market_regime": ["market_regime_high_vol", "vol_quantile_252", "trend_state"],
    "calendar": ["day_of_week", "is_month_end"],
}


def _cfg(config: dict | None) -> dict:
    features = (config or {}).get("features", config or {})
    merged = dict(_DEFAULTS)
    merged.update({k: v for k, v in (features or {}).items() if v is not None})
    return merged


def _safe_zscore(value: pd.Series, window: int) -> pd.Series:
    mean = value.rolling(window, min_periods=window).mean()
    std = value.rolling(window, min_periods=window).std(ddof=0)
    return (value - mean) / std.replace(0, np.nan)


def _per_ticker_features(group: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = group.droplevel("Ticker").copy()
    dates = g.index  # DatetimeIndex of trading days for this ticker
    close = g["Adj Close"]
    raw_close = g["Close"]
    log_close = np.log(close)

    # --- returns ---------------------------------------------------------
    r1 = log_close.diff()
    g["log_return_1"] = r1
    g["abs_return_1"] = r1.abs()
    g["squared_return_1"] = r1.pow(2)
    for lag in cfg["return_lags"]:
        g[f"log_return_{lag}"] = log_close.diff(lag)
    g["intraday_return"] = np.log(g["Close"] / g["Open"])
    g["overnight_return"] = np.log(g["Open"] / g["Close"].shift(1))  # close-to-open gap

    # --- ranges & daily realized variance measures -----------------------
    hl_range = np.log(g["High"] / g["Low"])
    g["hl_range"] = hl_range
    gk_var = garman_klass_variance(g["Open"], g["High"], g["Low"], g["Close"])
    park_var = parkinson_variance(g["High"], g["Low"])

    # --- volume ----------------------------------------------------------
    dollar_volume = g["Close"] * g["Volume"]
    g["volume_change_1"] = np.log(g["Volume"].replace(0, np.nan)).diff()
    g["dollar_volume_change_1"] = np.log(dollar_volume.replace(0, np.nan)).diff()

    # --- rolling realized volatility / returns / range -------------------
    for w in cfg["realized_vol_windows"]:
        g[f"rolling_vol_{w}"] = r1.rolling(w, min_periods=w).std()
        downside = r1.where(r1 < 0, 0.0)
        g[f"downside_vol_{w}"] = downside.rolling(w, min_periods=w).std()
        g[f"rolling_mean_return_{w}"] = r1.rolling(w, min_periods=w).mean()
        g[f"rolling_hl_range_{w}"] = hl_range.rolling(w, min_periods=w).mean()

    for w in cfg["volume_windows"]:
        g[f"volume_zscore_{w}"] = _safe_zscore(g["Volume"], w)
        g[f"rolling_turnover_{w}"] = np.log(dollar_volume.rolling(w, min_periods=w).mean())

    for w in cfg["moving_average_windows"]:
        ma = close.rolling(w, min_periods=w).mean()
        g[f"ma_gap_{w}"] = close / ma - 1.0

    # --- HAR components on daily Garman-Klass variance -------------------
    har = cfg["har_components"]
    g["har_daily"] = gk_var
    g["har_weekly"] = gk_var.rolling(int(har["weekly"]), min_periods=int(har["weekly"])).mean()
    g["har_monthly"] = gk_var.rolling(int(har["monthly"]), min_periods=int(har["monthly"])).mean()

    # --- historical volatility estimates (GK / Parkinson) ---------------
    for w in cfg["hv_windows"]:
        # GK variance is >= 0 on valid OHLC; clip defends against corrupt inputs.
        g[f"gk_hv_{w}"] = np.sqrt(gk_var.rolling(w, min_periods=w).mean().clip(lower=0.0))
        g[f"parkinson_hv_{w}"] = np.sqrt(park_var.rolling(w, min_periods=w).mean().clip(lower=0.0))

    # --- drawdown --------------------------------------------------------
    dw = int(cfg["drawdown_window"])
    trailing_peak = raw_close.rolling(dw, min_periods=min(20, dw)).max()
    g[f"rolling_drawdown_{dw}"] = raw_close / trailing_peak - 1.0

    # --- EWMA vol --------------------------------------------------------
    for span in cfg["ewma_spans"]:
        variance = r1.pow(2).ewm(span=span, adjust=False, min_periods=span).mean()
        g[f"ewma_vol_{span}"] = np.sqrt(variance)

    # --- vol-of-vol and term slopes -------------------------------------
    rv_windows = cfg["realized_vol_windows"]
    base_vol = g[f"rolling_vol_{rv_windows[0]}"]
    for w in cfg["vol_of_vol_windows"]:
        g[f"vol_of_vol_{w}"] = base_vol.rolling(w, min_periods=w).std()
    if {"rolling_vol_5", "rolling_vol_21"}.issubset(g.columns):
        g["vol_term_slope_5_21"] = g["rolling_vol_5"] - g["rolling_vol_21"]
    if {"rolling_vol_21", "rolling_vol_63"}.issubset(g.columns):
        g["vol_term_slope_21_63"] = g["rolling_vol_21"] - g["rolling_vol_63"]

    # --- trend state & trailing vol-quantile regime ---------------------
    ma_long = close.rolling(dw, min_periods=dw).mean()
    trend = (close > ma_long).astype(float)
    trend[ma_long.isna()] = np.nan
    g["trend_state"] = trend

    rqw = int(cfg["regime_quantile_window"])
    if "rolling_vol_21" in g.columns:
        g["vol_quantile_252"] = (
            g["rolling_vol_21"].rolling(rqw, min_periods=min(63, rqw)).rank(pct=True)
        )

    # --- calendar controls ----------------------------------------------
    g["day_of_week"] = dates.dayofweek.astype(float)
    g["is_month_end"] = dates.is_month_end.astype(float)

    g["Ticker"] = group.index.get_level_values("Ticker")[0]
    return g.reset_index().set_index(["Date", "Ticker"])


def add_features(panel_with_targets: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = _cfg(config)
    df = panel_with_targets.copy().sort_index()
    pieces = [
        _per_ticker_features(group, cfg) for _, group in df.groupby(level="Ticker", sort=False)
    ]
    out = pd.concat(pieces).sort_index()

    if "SPY" not in out.index.get_level_values("Ticker"):
        raise ValueError("SPY is required to construct market features")

    # --- SPY market features (joined by date) ---------------------------
    spy = out.xs("SPY", level="Ticker").sort_index()
    market_return = spy["log_return_1"]
    market_vol = spy.get("rolling_vol_21", spy["log_return_1"].rolling(21, min_periods=21).std())
    regime_window = int(cfg["regime_window"])
    trailing_threshold = market_vol.rolling(regime_window, min_periods=20).median()
    regime = (market_vol > trailing_threshold).astype(float)
    regime[trailing_threshold.isna()] = np.nan

    dates = out.index.get_level_values("Date")
    out["market_return_spy"] = dates.map(market_return)
    out["market_rolling_vol_spy"] = dates.map(market_vol)
    out["market_regime_high_vol"] = dates.map(regime)
    out["sector_relative_return"] = out["log_return_1"] - out["market_return_spy"]

    # --- cross-sectional features (median ETF move + rank) --------------
    date_group = out.groupby(level="Date")["log_return_1"]
    out["cross_sectional_return_rank"] = date_group.rank(pct=True)
    median_return = date_group.transform("median")
    out["median_market_return"] = median_return
    out["relative_to_median"] = out["log_return_1"] - median_return

    # --- rolling beta / correlation to SPY (trailing) -------------------
    beta_w = int(cfg["beta_corr_window"])
    beta_pieces = []
    for ticker, grp in out.groupby(level="Ticker", sort=False):
        gg = grp.droplevel("Ticker").sort_index()
        ri = gg["log_return_1"]
        rm = pd.Series(gg.index.map(market_return), index=gg.index)
        cov = ri.rolling(beta_w, min_periods=beta_w).cov(rm)
        var_m = rm.rolling(beta_w, min_periods=beta_w).var()
        part = pd.DataFrame(
            {
                f"beta_spy_{beta_w}": cov / var_m,
                f"corr_spy_{beta_w}": ri.rolling(beta_w, min_periods=beta_w).corr(rm),
            }
        )
        part["Ticker"] = ticker
        beta_pieces.append(part.reset_index().set_index(["Date", "Ticker"]))
    out = out.join(pd.concat(beta_pieces))
    return out.sort_index()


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
