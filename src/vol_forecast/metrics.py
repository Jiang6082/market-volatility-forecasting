"""Forecast-accuracy metrics for variance forecasts.

All functions operate on **variance** (not volatility) in the original scale and
expect strictly-positive predictions (guaranteed by the models' log-variance
parameterisation). QLIKE is the primary loss; RMSE/MAE are secondary; Spearman
is a ranking diagnostic. Diebold-Mariano compares two models' loss series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_FLOOR = 1e-12


def _clean_pair(y_true, y_pred, floor: float = _FLOOR):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = np.clip(yt[mask], floor, None)
    yp = np.clip(yp[mask], floor, None)
    return yt, yp


def qlike_series(y_true, y_pred, floor: float = _FLOOR) -> np.ndarray:
    """Per-observation QLIKE: r/h - ln(r/h) - 1, with r=true var, h=forecast var.

    Non-negative, zero only at a perfect forecast; the standard loss for
    comparing conditional-variance forecasts (robust to a noisy variance proxy).
    """
    yt, yp = _clean_pair(y_true, y_pred, floor)
    ratio = yt / yp
    return ratio - np.log(ratio) - 1.0


def qlike(y_true, y_pred, floor: float = _FLOOR) -> float:
    s = qlike_series(y_true, y_pred, floor)
    return float(np.mean(s)) if s.size else float("nan")


def rmse(y_true, y_pred, floor: float = _FLOOR) -> float:
    yt, yp = _clean_pair(y_true, y_pred, floor)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def mae(y_true, y_pred, floor: float = _FLOOR) -> float:
    yt, yp = _clean_pair(y_true, y_pred, floor)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def spearman(y_true, y_pred, floor: float = _FLOOR) -> float:
    yt, yp = _clean_pair(y_true, y_pred, floor)
    if yt.size < 3 or np.all(yp == yp[0]):
        return float("nan")
    return float(stats.spearmanr(yt, yp).statistic)


def all_metrics(y_true, y_pred, floor: float = _FLOOR) -> dict[str, float]:
    return {
        "QLIKE": qlike(y_true, y_pred, floor),
        "RMSE": rmse(y_true, y_pred, floor),
        "MAE": mae(y_true, y_pred, floor),
        "Spearman": spearman(y_true, y_pred, floor),
        "N": int(np.isfinite(np.asarray(y_true, float)).sum()),
    }


def diebold_mariano(
    y_true, pred_a, pred_b, loss: str = "qlike", floor: float = _FLOOR
) -> dict[str, float]:
    """Diebold-Mariano test that model A and B have equal expected loss.

    Returns the DM statistic and two-sided p-value plus the mean loss
    difference (A - B); a negative mean and negative stat favour A. Uses a
    small-sample (t) correction via a Newey-West-free unit-lag assumption
    appropriate for one-step-ahead forecasts.
    """
    yt = np.asarray(y_true, float)
    pa = np.asarray(pred_a, float)
    pb = np.asarray(pred_b, float)
    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb = yt[mask], pa[mask], pb[mask]
    if loss == "qlike":
        la = qlike_series(yt, pa, floor)
        lb = qlike_series(yt, pb, floor)
    elif loss == "se":
        yt_c = np.clip(yt, floor, None)
        la = (yt_c - np.clip(pa, floor, None)) ** 2
        lb = (yt_c - np.clip(pb, floor, None)) ** 2
    else:
        raise ValueError(f"Unknown loss {loss!r}")
    d = la - lb
    n = d.size
    if n < 8 or np.allclose(d.std(), 0.0):
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_loss_diff": float(d.mean())}
    dm = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    p = float(2 * stats.t.sf(abs(dm), df=n - 1))
    return {"dm_stat": float(dm), "p_value": p, "mean_loss_diff": float(d.mean())}


def _newey_west_lrv(d: np.ndarray, lags: int) -> float:
    """Bartlett-kernel Newey-West long-run variance of a loss-difference series."""
    n = d.size
    dm = d - d.mean()
    lrv = float(np.dot(dm, dm) / n)  # gamma_0
    for k in range(1, lags + 1):
        gamma_k = float(np.dot(dm[k:], dm[:-k]) / n)
        weight = 1.0 - k / (lags + 1)
        lrv += 2.0 * weight * gamma_k
    return max(lrv, 1e-18)


def diebold_mariano_hac(
    y_true, pred_a, pred_b, loss: str = "qlike", horizon: int = 1, floor: float = _FLOOR
) -> dict[str, float]:
    """HAC (Newey-West) Diebold-Mariano for multi-step / overlapping forecasts.

    Uses ``horizon - 1`` Bartlett lags (the overlap of an h-step forecast) and
    the Harvey-Leybourne-Newbold small-sample correction, comparing to a
    t(n-1) distribution. A negative statistic favours model A.
    """
    yt = np.asarray(y_true, float)
    pa = np.asarray(pred_a, float)
    pb = np.asarray(pred_b, float)
    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb = yt[mask], pa[mask], pb[mask]
    if loss == "qlike":
        d = qlike_series(yt, pa, floor) - qlike_series(yt, pb, floor)
    elif loss == "se":
        yt_c = np.clip(yt, floor, None)
        d = (yt_c - np.clip(pa, floor, None)) ** 2 - (yt_c - np.clip(pb, floor, None)) ** 2
    else:
        raise ValueError(f"Unknown loss {loss!r}")
    n = d.size
    h = max(1, int(horizon))
    lags = h - 1
    if n < max(8, 2 * h) or np.allclose(d.std(), 0.0):
        return {
            "dm_stat": float("nan"),
            "p_value": float("nan"),
            "mean_loss_diff": float(d.mean()) if n else float("nan"),
            "hac_lags": lags,
        }
    lrv = _newey_west_lrv(d, lags)
    dm_stat = d.mean() / np.sqrt(lrv / n)
    # Harvey-Leybourne-Newbold small-sample correction.
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-8))
    dm_corrected = dm_stat * hln
    p = float(2 * stats.t.sf(abs(dm_corrected), df=n - 1))
    return {
        "dm_stat": float(dm_corrected),
        "p_value": p,
        "mean_loss_diff": float(d.mean()),
        "hac_lags": lags,
    }


def metrics_by_group(
    df: pd.DataFrame, y_true_col: str, pred_col: str, group_col: str, floor: float = _FLOOR
) -> pd.DataFrame:
    """QLIKE/RMSE/MAE/Spearman for one prediction column, grouped by a column."""
    rows = []
    for key, g in df.groupby(group_col, sort=True):
        m = all_metrics(g[y_true_col], g[pred_col], floor)
        rows.append({group_col: key, **m})
    return pd.DataFrame(rows).set_index(group_col)
