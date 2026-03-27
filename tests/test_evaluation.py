"""Phase 8 evaluation functions on a synthetic predictions frame."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast import evaluation as ev


def _preds(n_dates: int = 200, tickers=("SPY", "XLF")) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    rows = []
    for d in dates:
        for t in tickers:
            y = float(np.clip(rng.gamma(2.0, 1e-4), 1e-8, None))
            rows.append(
                {
                    "Date": d,
                    "Ticker": t,
                    "y_true": y,
                    "regime_vol": y,
                    "fold_id": 0,
                    "year": d.year,
                    "good": y * rng.uniform(0.9, 1.1),  # close forecast
                    "persistence": y * rng.uniform(0.5, 2.0),  # noisier
                }
            )
    return pd.DataFrame(rows).set_index(["Date", "Ticker"])


def test_model_columns_excludes_context():
    preds = _preds()
    assert set(ev.model_columns(preds)) == {"good", "persistence"}


def test_overall_table_ranks_better_model_first():
    preds = _preds()
    overall = ev.overall_table(preds, ["good", "persistence"])
    assert overall.index[0] == "good"
    assert overall.loc["good", "QLIKE"] < overall.loc["persistence", "QLIKE"]


def test_by_year_and_regime_shapes():
    preds = _preds()
    yr = ev.by_year(preds, ["good", "persistence"])
    reg = ev.by_regime(preds, ["good", "persistence"])
    assert list(yr.columns) == ["good", "persistence"]
    assert set(reg.index) <= {"low_vol", "mid_vol", "high_vol"}


def test_bootstrap_cis_bracket_point_estimate():
    preds = _preds()
    boot = ev.bootstrap_qlike_cis(preds, ["good", "persistence"], n_boot=200, seed=1)
    for m in ["good", "persistence"]:
        assert boot.loc[m, "ci_low"] <= boot.loc[m, "QLIKE"] <= boot.loc[m, "ci_high"]


def test_dm_table_favours_better_model():
    preds = _preds()
    dm = ev.dm_table(preds, ["good", "persistence"], benchmarks=("persistence",))
    assert dm.loc["good", "dm_stat_vs_persistence"] < 0


def test_spike_residuals_keys():
    preds = _preds()
    s = ev.spike_residuals(preds, "good")
    assert {"spike_qlike", "calm_qlike", "spike_bias_mean_pred_minus_true", "n_spike"} <= set(s)
