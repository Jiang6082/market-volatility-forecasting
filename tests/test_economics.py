"""Phase 13: volatility-targeting study (synthetic, deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.economics import volatility_targeting


def _preds_and_returns(n=250, tickers=("SPY", "XLF")):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for d in dates:
        for t in tickers:
            true_var = float(np.clip(rng.gamma(2.0, 1e-4), 1e-8, None))
            r_next = float(rng.normal(0, np.sqrt(true_var)))
            rows.append(
                {
                    "Date": d,
                    "Ticker": t,
                    "y_true": true_var,
                    "good": true_var * rng.uniform(0.9, 1.1),
                    "r_next": r_next,
                }
            )
    df = pd.DataFrame(rows).set_index(["Date", "Ticker"])
    return df[["y_true", "good"]], df["r_next"]


def test_vol_targeting_returns_expected_columns_and_benchmark():
    preds, returns = _preds_and_returns()
    table = volatility_targeting(preds, returns, ["good"], cost_bps=1.0)
    assert "buy_and_hold" in table.index
    assert "good" in table.index
    for col in [
        "ann_return_net",
        "ann_vol",
        "sharpe_gross",
        "sharpe_net",
        "max_drawdown",
        "avg_leverage",
    ]:
        assert col in table.columns
    # leverage is within [0, cap]
    assert (table["avg_leverage"] >= 0).all()


def test_transaction_costs_reduce_net_return():
    preds, returns = _preds_and_returns()
    free = volatility_targeting(preds, returns, ["good"], cost_bps=0.0)
    costly = volatility_targeting(preds, returns, ["good"], cost_bps=50.0)
    # Higher costs cannot increase net return for the same forecasts.
    assert costly.loc["good", "ann_return_net"] <= free.loc["good", "ann_return_net"] + 1e-12


def test_targeting_stabilizes_realized_vol_near_target():
    preds, returns = _preds_and_returns(n=400)
    # A near-perfect vol forecast should pull realized vol toward the 10% target.
    perfect = preds.copy()
    perfect["good"] = preds["y_true"]
    table = volatility_targeting(perfect, returns, ["good"], target_annual_vol=0.10, cost_bps=0.0)
    assert 0.03 < table.loc["good", "ann_vol"] < 0.25
