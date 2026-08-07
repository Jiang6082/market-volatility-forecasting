"""Phase 12: probabilistic scoring (CRPS, coverage) and multi-horizon targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.probabilistic import crps_gaussian, probabilistic_table


def test_crps_gaussian_lower_for_better_mean():
    y = np.zeros(5)
    close = crps_gaussian(y, np.zeros(5), np.ones(5))
    far = crps_gaussian(y, np.full(5, 3.0), np.ones(5))
    assert np.all(far > close)


def _preds(n=300):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for d in dates:
        y = float(np.clip(rng.gamma(2.0, 1e-4), 1e-8, None))
        rows.append(
            {
                "Date": d,
                "Ticker": "SPY",
                "y_true": y,
                "good": y * rng.uniform(0.9, 1.1),
                "bad": y * rng.uniform(0.3, 3.0),
            }
        )
    return pd.DataFrame(rows).set_index(["Date", "Ticker"])


def test_probabilistic_table_shape_and_ranking():
    preds = _preds()
    tbl = probabilistic_table(preds, ["good", "bad"], nominal=0.9)
    assert {"CRPS_logvar", "sigma_logvar", "coverage_90", "mean_interval_width"} <= set(tbl.columns)
    # the tighter/better model has lower CRPS
    assert tbl.loc["good", "CRPS_logvar"] < tbl.loc["bad", "CRPS_logvar"]
    # coverage is a valid probability
    assert 0.0 <= tbl.loc["good", "coverage_90"] <= 1.0


def test_multihorizon_target_is_forward_mean():
    from vol_forecast.data import make_synthetic_panel
    from vol_forecast.features import add_features
    from vol_forecast.multihorizon import horizon_target
    from vol_forecast.targets import add_targets, garman_klass_variance

    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=60)
    featured = add_features(add_targets(panel), {"features": {}})
    tgt = horizon_target(featured, horizon=5)
    spy = featured.xs("SPY", level="Ticker")
    gk = garman_klass_variance(spy["Open"], spy["High"], spy["Low"], spy["Close"])
    # target at row 0 == mean of GK variance on days 1..5
    expected = gk.iloc[1:6].mean()
    got = tgt.xs("SPY", level="Ticker").iloc[0]
    assert np.isclose(got, expected)
    # last `horizon` rows have no target
    assert tgt.xs("SPY", level="Ticker").iloc[-5:].isna().all()
