"""Out-of-sample evaluation and quant diagnostics (Phase 8).

Consumes the per-row predictions saved by the backtest (never retrains models)
and produces: overall / per-ticker / per-year / per-regime metrics, a ranking
table with bootstrap confidence intervals, Diebold-Mariano tests against
persistence and HAR, and residual analysis during volatility spikes. Figures
and permutation importance live in ``reporting.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.metrics import all_metrics, diebold_mariano, qlike_series

BASE_COLS = {"y_true", "regime_vol", "fold_id", "year"}


def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index(["Date", "Ticker"])
    return df


def model_columns(preds: pd.DataFrame) -> list[str]:
    return [c for c in preds.columns if c not in BASE_COLS]


def overall_table(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = {m: all_metrics(preds["y_true"], preds[m]) for m in models}
    return pd.DataFrame(rows).T.sort_values("QLIKE")


def _metrics_by(preds: pd.DataFrame, models: list[str], key) -> pd.DataFrame:
    """QLIKE for each model by a grouping key (column name or index level)."""
    out = {}
    grouped = preds.groupby(key) if key in preds.columns else preds.groupby(level=key)
    for name, g in grouped:
        out[name] = {m: all_metrics(g["y_true"], g[m])["QLIKE"] for m in models}
    return pd.DataFrame(out).T


def by_ticker(preds, models):
    return _metrics_by(preds, models, "Ticker")


def by_year(preds, models):
    return _metrics_by(preds, models, "year")


def add_regime(preds: pd.DataFrame, low_q: float = 0.33, high_q: float = 0.66) -> pd.DataFrame:
    """Bucket rows into low/mid/high trailing-volatility regimes (global quantiles)."""
    out = preds.copy()
    lo, hi = out["regime_vol"].quantile([low_q, high_q])
    out["regime"] = np.where(
        out["regime_vol"] <= lo, "low_vol", np.where(out["regime_vol"] >= hi, "high_vol", "mid_vol")
    )
    return out


def by_regime(preds, models):
    return _metrics_by(add_regime(preds), models, "regime")


def bootstrap_qlike_cis(
    preds: pd.DataFrame, models: list[str], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> pd.DataFrame:
    """Date-block bootstrap CIs for each model's mean QLIKE (dependence-robust)."""
    rng = np.random.default_rng(seed)
    dates = preds.index.get_level_values("Date")
    unique_dates = np.array(sorted(dates.unique()))
    # Precompute per-date mean QLIKE per model.
    per_date = {}
    for m in models:
        s = pd.Series(qlike_series(preds["y_true"], preds[m]), index=preds.index)
        per_date[m] = s.groupby(level="Date").mean()
    rows = {}
    for m in models:
        means = per_date[m].reindex(unique_dates).to_numpy()
        boot = np.empty(n_boot)
        n = len(unique_dates)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot[b] = np.nanmean(means[idx])
        rows[m] = {
            "QLIKE": float(np.nanmean(means)),
            "ci_low": float(np.quantile(boot, alpha / 2)),
            "ci_high": float(np.quantile(boot, 1 - alpha / 2)),
        }
    return pd.DataFrame(rows).T.sort_values("QLIKE")


def dm_table(preds: pd.DataFrame, models: list[str], benchmarks=("persistence", "har_ols")):
    """Diebold-Mariano of each model vs each benchmark (QLIKE loss)."""
    rows = []
    for m in models:
        row = {"model": m}
        for b in benchmarks:
            if b in preds.columns and m != b:
                dm = diebold_mariano(preds["y_true"], preds[m], preds[b], loss="qlike")
                row[f"dm_stat_vs_{b}"] = dm["dm_stat"]
                row[f"p_value_vs_{b}"] = dm["p_value"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def spike_residuals(preds: pd.DataFrame, model: str, top_q: float = 0.95) -> dict:
    """Error behaviour on the highest-volatility days (>= top_q of regime_vol)."""
    thr = preds["regime_vol"].quantile(top_q)
    spike = preds[preds["regime_vol"] >= thr]
    calm = preds[preds["regime_vol"] < thr]
    return {
        "spike_qlike": all_metrics(spike["y_true"], spike[model])["QLIKE"],
        "calm_qlike": all_metrics(calm["y_true"], calm[model])["QLIKE"],
        "spike_bias_mean_pred_minus_true": float((spike[model] - spike["y_true"]).mean()),
        "n_spike": int(len(spike)),
    }
