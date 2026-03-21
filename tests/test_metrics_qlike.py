"""Phase 6 metrics: QLIKE, RMSE/MAE, Spearman, Diebold-Mariano."""

from __future__ import annotations

import numpy as np

from vol_forecast.metrics import all_metrics, diebold_mariano, mae, qlike, rmse, spearman


def test_qlike_is_zero_for_perfect_forecast():
    y = np.array([1e-4, 4e-4, 9e-4, 1e-3])
    assert qlike(y, y) == 0.0


def test_qlike_is_positive_and_penalizes_error():
    y = np.array([1e-4, 4e-4, 9e-4, 1e-3])
    worse = y * 3.0
    assert qlike(y, worse) > 0
    # A closer forecast scores lower QLIKE than a farther one.
    assert qlike(y, y * 1.2) < qlike(y, y * 3.0)


def test_rmse_mae_basic():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 5.0])
    assert rmse(y, p) > 0
    assert np.isclose(mae(y, p), 2.0 / 3.0)


def test_spearman_monotonic():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    p = np.array([2.0, 3.0, 1.0, 9.0, 12.0])
    assert -1.0 <= spearman(y, p) <= 1.0


def test_all_metrics_keys():
    y = np.array([1e-4, 4e-4, 9e-4])
    m = all_metrics(y, y)
    assert set(m) == {"QLIKE", "RMSE", "MAE", "Spearman", "N"}
    assert m["N"] == 3


def test_diebold_mariano_identical_predictions():
    rng = np.random.default_rng(0)
    y = np.clip(rng.gamma(2.0, 1e-4, size=200), 1e-8, None)
    a = y * rng.uniform(0.8, 1.2, size=200)
    dm = diebold_mariano(y, a, a)
    assert dm["mean_loss_diff"] == 0.0


def test_diebold_mariano_favours_better_model():
    rng = np.random.default_rng(1)
    y = np.clip(rng.gamma(2.0, 1e-4, size=400), 1e-8, None)
    good = y * rng.uniform(0.95, 1.05, size=400)  # close
    bad = y * rng.uniform(0.3, 3.0, size=400)  # noisy
    dm = diebold_mariano(y, good, bad)
    assert dm["mean_loss_diff"] < 0  # A (good) has lower loss than B (bad)
    assert dm["dm_stat"] < 0
