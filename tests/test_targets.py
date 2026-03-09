import numpy as np
import pandas as pd
import pytest

from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import feature_columns
from vol_forecast.targets import (
    TARGET_COLUMNS,
    add_targets,
    assert_target_alignment,
    drop_rows_without_target,
    garman_klass_variance,
    parkinson_variance,
    parkinson_volatility,
    resolve_target_column,
    squared_log_return,
)


def _fixture_panel() -> pd.DataFrame:
    """Tiny, hand-computable 3-day panel for a single ticker."""
    rows = [
        # Date, O, H, L, C, Adj Close, V
        ("2020-01-02", 100.0, 110.0, 90.0, 105.0, 105.0, 1000),
        ("2020-01-03", 105.0, 108.0, 100.0, 102.0, 102.0, 1100),
        ("2020-01-06", 102.0, 104.0, 98.0, 101.0, 101.0, 1200),
    ]
    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["Ticker"] = "AAA"
    return df.set_index(["Date", "Ticker"]).sort_index()


# ---------------------------------------------------------------------------
# Estimator formulas vs independently hand-computed numbers
# ---------------------------------------------------------------------------
def test_parkinson_formula_matches_definition():
    panel = make_synthetic_panel(periods=5)
    values = parkinson_volatility(panel["High"], panel["Low"])
    expected = np.sqrt((np.log(panel["High"] / panel["Low"]) ** 2) / (4 * np.log(2)))
    assert np.allclose(values, expected)


def test_garman_klass_variance_hand_computed():
    p = _fixture_panel().xs("AAA", level="Ticker")
    gk = garman_klass_variance(p["Open"], p["High"], p["Low"], p["Close"])
    # Day 1: 0.5*ln(110/90)^2 - (2ln2-1)*ln(105/100)^2  (computed by hand)
    assert gk.iloc[0] == pytest.approx(0.01921483, abs=1e-6)
    # Day 2: 0.5*ln(108/100)^2 - (2ln2-1)*ln(102/105)^2
    assert gk.iloc[1] == pytest.approx(0.00263682, abs=1e-6)


def test_parkinson_and_squared_return_hand_computed():
    p = _fixture_panel().xs("AAA", level="Ticker")
    pv = parkinson_variance(p["High"], p["Low"])
    assert pv.iloc[0] == pytest.approx(0.01452291, abs=1e-6)  # ln(110/90)^2 / (4 ln2)
    sq = squared_log_return(p["Adj Close"])
    assert np.isnan(sq.iloc[0])  # no prior close on day 1
    assert sq.iloc[1] == pytest.approx(0.00084048, abs=1e-6)  # ln(102/105)^2


def test_garman_klass_variance_is_nonnegative():
    panel = make_synthetic_panel(periods=200, seed=3)
    gk = garman_klass_variance(panel["Open"], panel["High"], panel["Low"], panel["Close"])
    assert (gk.dropna() >= 0).all()


# ---------------------------------------------------------------------------
# Next-day alignment and the prediction-time contract
# ---------------------------------------------------------------------------
def test_primary_target_is_next_day_gk_variance():
    out = add_targets(_fixture_panel())
    aaa = out.xs("AAA", level="Ticker")
    gk = garman_klass_variance(aaa["Open"], aaa["High"], aaa["Low"], aaa["Close"])
    # target at day t == realized GK variance on day t+1
    assert aaa.iloc[0]["target_gk_var_next"] == pytest.approx(gk.iloc[1])
    assert aaa.iloc[1]["target_gk_var_next"] == pytest.approx(gk.iloc[2])
    # last row has no t+1 target
    assert np.isnan(aaa.iloc[-1]["target_gk_var_next"])


def test_all_targets_align_and_last_row_is_nan():
    out = add_targets(make_synthetic_panel(tickers=("SPY", "XLF"), periods=40))
    assert_target_alignment(out)
    for ticker in ("SPY", "XLF"):
        last = out.xs(ticker, level="Ticker").iloc[-1]
        for col in TARGET_COLUMNS:
            assert np.isnan(last[col])


def test_targets_are_shifted_one_day_ahead():
    panel = make_synthetic_panel(periods=40)
    out = add_targets(panel)
    assert_target_alignment(out)
    spy = out.xs("SPY", level="Ticker")
    assert np.isclose(spy.iloc[0]["target_parkinson_next"], spy.iloc[1]["realized_parkinson"])
    assert np.isnan(spy.iloc[-1]["target_parkinson_next"])


def test_secondary_return_target_uses_adjusted_close():
    panel = make_synthetic_panel(periods=40)
    out = add_targets(panel)
    spy_panel = panel.xs("SPY", level="Ticker")
    spy_targets = out.xs("SPY", level="Ticker")
    expected = np.log(spy_panel.iloc[1]["Adj Close"] / spy_panel.iloc[0]["Adj Close"])
    raw_close_return = np.log(spy_panel.iloc[1]["Close"] / spy_panel.iloc[0]["Close"])
    assert np.isclose(spy_targets.iloc[0]["target_log_return_next"], expected)
    assert not np.isclose(expected, raw_close_return)


def test_drop_rows_without_target_removes_final_observation():
    out = add_targets(make_synthetic_panel(tickers=("SPY", "XLF"), periods=30))
    kept = drop_rows_without_target(out, "target_gk_var_next")
    assert len(kept) == len(out) - 2  # one dropped final row per ticker
    assert kept["target_gk_var_next"].notna().all()


# ---------------------------------------------------------------------------
# Leakage contract: a target at t depends only on t+1, never on later rows
# ---------------------------------------------------------------------------
def test_target_at_t_is_invariant_to_far_future_prices():
    panel = make_synthetic_panel(periods=60)
    base = add_targets(panel)
    dates = base.xs("SPY", level="Ticker").index
    t = dates[30]

    # Mutate everything strictly after t+1; the target at t (realized on t+1)
    # must not move.
    mutated = panel.copy()
    far_future = dates[32:]
    idx = pd.MultiIndex.from_product([far_future, ["SPY"]], names=["Date", "Ticker"])
    mutated.loc[mutated.index.intersection(idx), ["Open", "High", "Low", "Close", "Adj Close"]] *= (
        5.0
    )
    changed = add_targets(mutated)

    for col in ("target_gk_var_next", "target_parkinson_var_next", "target_sq_return_next"):
        assert base.loc[(t, "SPY"), col] == pytest.approx(changed.loc[(t, "SPY"), col])


# ---------------------------------------------------------------------------
# Config resolution + feature-matrix exclusion
# ---------------------------------------------------------------------------
def test_resolve_target_column_uses_config_primary():
    assert resolve_target_column({"target": {"primary": "garman_klass"}}) == "target_gk_var_next"
    assert (
        resolve_target_column({"target": {"primary": "parkinson"}}) == "target_parkinson_var_next"
    )
    assert resolve_target_column({}) == "target_gk_var_next"  # default
    with pytest.raises(ValueError, match="Unknown target primary"):
        resolve_target_column({"target": {"primary": "vix"}})


def test_target_columns_never_enter_the_feature_matrix():
    out = add_targets(make_synthetic_panel(tickers=("SPY", "XLF"), periods=40))
    cols = feature_columns(out)
    assert not any(c.startswith("target_") for c in cols)
