import numpy as np

from vol_forecast.data import make_synthetic_panel
from vol_forecast.targets import add_targets, assert_target_alignment, parkinson_volatility


def test_parkinson_formula_matches_definition():
    panel = make_synthetic_panel(periods=5)
    values = parkinson_volatility(panel["High"], panel["Low"])
    expected = np.sqrt((np.log(panel["High"] / panel["Low"]) ** 2) / (4 * np.log(2)))
    assert np.allclose(values, expected)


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
