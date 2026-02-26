from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def regression_metrics(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    if len(yt) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "Spearman": np.nan, "N": 0}
    spear = spearmanr(yt, yp).correlation if len(yt) > 2 else np.nan
    residual = yt - yp
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return {
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "Spearman": float(spear) if spear is not None else np.nan,
        "N": int(len(yt)),
    }


def evaluate_predictions(df: pd.DataFrame, target: str, prediction_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in prediction_cols:
        metrics = regression_metrics(df[target], df[col])
        metrics["model"] = col
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("model").sort_values("MAE")


def performance_by_etf(df: pd.DataFrame, target: str, pred_col: str) -> pd.DataFrame:
    rows = []
    for ticker, group in df.groupby(level="Ticker"):
        metrics = regression_metrics(group[target], group[pred_col])
        metrics["Ticker"] = ticker
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("Ticker").sort_values("MAE")


def add_target_regime(
    df: pd.DataFrame, target: str, low_q: float = 0.33, high_q: float = 0.67
) -> pd.DataFrame:
    out = df.copy()
    low = out[target].quantile(low_q)
    high = out[target].quantile(high_q)
    out["target_regime"] = np.select(
        [out[target] <= low, out[target] >= high],
        ["low_vol", "high_vol"],
        default="mid_vol",
    )
    return out


def performance_by_regime(df: pd.DataFrame, target: str, pred_col: str) -> pd.DataFrame:
    regimed = add_target_regime(df, target)
    rows = []
    for regime, group in regimed.groupby("target_regime"):
        metrics = regression_metrics(group[target], group[pred_col])
        metrics["regime"] = regime
        rows.append(metrics)
    order = ["low_vol", "mid_vol", "high_vol"]
    result = pd.DataFrame(rows).set_index("regime")
    return result.reindex([idx for idx in order if idx in result.index])


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
