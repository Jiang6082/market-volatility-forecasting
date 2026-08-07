"""Multi-horizon targets: average daily variance over the next h trading days.

The horizon-h target is the **mean** daily Garman-Klass variance realized over
days t+1..t+h (not the sum), so it stays on the same scale as the 1-day target
and the daily baselines/HAR remain directly comparable. h=1 reduces exactly to
the primary target.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from vol_forecast.backtest import model_columns, walk_forward_predict
from vol_forecast.dataset import load_or_build_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.metrics import all_metrics, diebold_mariano_hac
from vol_forecast.targets import add_targets, drop_rows_without_target, garman_klass_variance

# Lighter default model set for the horizon sweep (MLP omitted for runtime).
_DEFAULT_HORIZON_MODELS = ["persistence", "rolling_mean", "har_ols", "ridge", "gbrt"]


def horizon_target(featured: pd.DataFrame, horizon: int) -> pd.Series:
    """Mean daily GK variance over t+1..t+h, indexed at t (per ticker)."""
    pieces = []
    for _, g in featured.groupby(level="Ticker", sort=False):
        gg = g.droplevel("Ticker").sort_index()
        gk = garman_klass_variance(gg["Open"], gg["High"], gg["Low"], gg["Close"])
        fwd_mean = gk.rolling(horizon).mean().shift(-horizon)  # mean of days t+1..t+h
        fwd_mean.index = g.index
        pieces.append(fwd_mean)
    return pd.concat(pieces).sort_index()


def build_horizon_frame(config: dict, horizon: int):
    panel = load_or_build_panel(config)
    featured = add_features(add_targets(panel), config)
    target_col = f"target_gk_avg_{horizon}"
    featured[target_col] = horizon_target(featured, horizon)
    features = feature_columns(featured)  # target_* columns are excluded by prefix
    clean = featured.replace([np.inf, -np.inf], np.nan).dropna(subset=[*features, target_col])
    clean = drop_rows_without_target(clean, target_col)
    return clean.sort_index(), features, target_col


def run_multi_horizon(
    config: dict, horizons=(5, 21), enabled: list[str] | None = None
) -> pd.DataFrame:
    cfg = copy.deepcopy(config)
    cfg.setdefault("models", {})["enabled"] = enabled or _DEFAULT_HORIZON_MODELS
    columns = {}
    for h in horizons:
        frame, features, target_col = build_horizon_frame(cfg, h)
        preds = walk_forward_predict(frame, features, target_col, cfg)
        models = model_columns(preds)
        columns[f"h{h}_QLIKE"] = {
            m: all_metrics(preds["y_true"], preds[m])["QLIKE"] for m in models
        }
    return pd.DataFrame(columns).sort_values(f"h{horizons[0]}_QLIKE")


def run_hac_dm(
    config: dict,
    horizons=(5, 21),
    benchmarks=("persistence", "har_ols"),
    enabled: list[str] | None = None,
) -> pd.DataFrame:
    """HAC-corrected Diebold-Mariano of the best model vs benchmarks per horizon.

    Because the h-day-average target overlaps across consecutive dates, the loss
    differential is autocorrelated; DM uses Newey-West with ``horizon-1`` lags.
    """
    cfg = copy.deepcopy(config)
    cfg.setdefault("models", {})["enabled"] = enabled or _DEFAULT_HORIZON_MODELS
    rows = []
    for h in horizons:
        frame, features, target_col = build_horizon_frame(cfg, h)
        preds = walk_forward_predict(frame, features, target_col, cfg)
        models = model_columns(preds)
        qlike = {m: all_metrics(preds["y_true"], preds[m])["QLIKE"] for m in models}
        best = min(qlike, key=qlike.get)
        for b in benchmarks:
            if b in preds.columns and b != best:
                dm = diebold_mariano_hac(
                    preds["y_true"], preds[best], preds[b], loss="qlike", horizon=h
                )
                rows.append(
                    {
                        "horizon": h,
                        "best_model": best,
                        "benchmark": b,
                        "dm_stat_hac": dm["dm_stat"],
                        "p_value": dm["p_value"],
                        "hac_lags": dm["hac_lags"],
                    }
                )
    return pd.DataFrame(rows)
