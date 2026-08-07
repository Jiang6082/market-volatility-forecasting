"""Probabilistic evaluation: CRPS, prediction intervals, and coverage.

Turns each model's point variance forecast into a predictive distribution by
treating log-variance as Gaussian with a spread ``sigma`` calibrated from the
model's own log residuals, i.e. variance is log-normal. We then score with CRPS
(on the log-variance scale, closed-form Gaussian CRPS) and check the empirical
coverage of central prediction intervals.

Note: ``sigma`` is calibrated on the evaluation-period residuals, so coverage is
a calibration diagnostic of the predictive spread, not a forward guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_FLOOR = 1e-12


def crps_gaussian(y, mu, sigma) -> np.ndarray:
    """Closed-form CRPS for a Gaussian predictive N(mu, sigma) and observation y."""
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    sigma = np.clip(np.asarray(sigma, float), 1e-12, None)
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def _log_resid_sigma(y_true, y_pred, floor: float = _FLOOR) -> float:
    lt = np.log(np.clip(np.asarray(y_true, float), floor, None))
    lp = np.log(np.clip(np.asarray(y_pred, float), floor, None))
    resid = lt - lp
    resid = resid[np.isfinite(resid)]
    return float(np.std(resid)) if resid.size else float("nan")


def probabilistic_table(
    preds: pd.DataFrame, models: list[str], nominal: float = 0.90, floor: float = _FLOOR
) -> pd.DataFrame:
    """Per-model CRPS (log-variance scale), interval coverage, and mean width."""
    z_a = float(stats.norm.ppf(0.5 + nominal / 2))
    y = np.clip(preds["y_true"].to_numpy(float), floor, None)
    log_y = np.log(y)
    rows = {}
    for m in models:
        pred = np.clip(preds[m].to_numpy(float), floor, None)
        mu = np.log(pred)
        sigma = _log_resid_sigma(y, pred, floor)
        crps = float(np.nanmean(crps_gaussian(log_y, mu, sigma)))
        lo = np.exp(mu - z_a * sigma)
        hi = np.exp(mu + z_a * sigma)
        coverage = float(np.mean((y >= lo) & (y <= hi)))
        width = float(np.mean(hi - lo))
        rows[m] = {
            "CRPS_logvar": crps,
            "sigma_logvar": sigma,
            f"coverage_{int(nominal * 100)}": coverage,
            "mean_interval_width": width,
        }
    return pd.DataFrame(rows).T.sort_values("CRPS_logvar")
