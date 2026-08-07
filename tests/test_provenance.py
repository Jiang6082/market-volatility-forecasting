"""Phase 17: cross-provider return comparison (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.provenance import compare_returns


def _prices(n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.Series(close, index=dates)


def test_identical_series_have_unit_correlation():
    s = _prices()
    res = compare_returns(s, s.copy())
    assert res["n_overlap"] == len(s) - 1
    assert np.isclose(res["return_corr"], 1.0)
    assert res["max_abs_return_diff"] < 1e-12


def test_scaled_series_agree_on_returns():
    # A constant price-level scaling (as different adjustment conventions do)
    # leaves log returns unchanged -> correlation 1, tiny diff.
    s = _prices(seed=1)
    scaled = s * 1.37
    res = compare_returns(s, scaled)
    assert np.isclose(res["return_corr"], 1.0)
    assert res["max_abs_return_diff"] < 1e-10


def test_unrelated_series_have_low_correlation():
    a = _prices(seed=2)
    b = _prices(seed=99)
    res = compare_returns(a, b)
    assert abs(res["return_corr"]) < 0.3
