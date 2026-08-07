"""Phase 14: HAC-corrected Diebold-Mariano metric."""

from __future__ import annotations

import numpy as np

from vol_forecast.metrics import diebold_mariano_hac


def _series(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = np.clip(rng.gamma(2.0, 1e-4, size=n), 1e-8, None)
    good = y * rng.uniform(0.95, 1.05, size=n)
    bad = y * rng.uniform(0.4, 2.5, size=n)
    return y, good, bad


def test_hac_dm_favours_better_model_and_sets_lags():
    y, good, bad = _series()
    dm = diebold_mariano_hac(y, good, bad, loss="qlike", horizon=5)
    assert dm["hac_lags"] == 4  # horizon - 1
    assert dm["dm_stat"] < 0  # A (good) beats B (bad)
    assert 0.0 <= dm["p_value"] <= 1.0


def test_hac_dm_identical_predictions_is_nan():
    y, good, _ = _series()
    dm = diebold_mariano_hac(y, good, good, loss="qlike", horizon=5)
    assert np.isnan(dm["dm_stat"]) and dm["mean_loss_diff"] == 0.0


def test_hac_widens_variance_under_positive_autocorrelation():
    # A loss-difference series with strong positive autocorrelation: the HAC
    # statistic (lags>0) should be smaller in magnitude than the iid one.
    rng = np.random.default_rng(1)
    n = 500
    y = np.clip(rng.gamma(2.0, 1e-4, size=n), 1e-8, None)
    # Build predictions so the QLIKE loss-difference is smooth (autocorrelated).
    drift = np.cumsum(rng.normal(0, 0.02, size=n))
    a = y * np.exp(0.1 * np.sin(np.linspace(0, 6, n)) + 0.05 * drift)
    b = y * np.exp(-0.1 * np.sin(np.linspace(0, 6, n)) - 0.05 * drift)
    iid = diebold_mariano_hac(y, a, b, loss="qlike", horizon=1)
    hac = diebold_mariano_hac(y, a, b, loss="qlike", horizon=21)
    assert abs(hac["dm_stat"]) < abs(iid["dm_stat"])
