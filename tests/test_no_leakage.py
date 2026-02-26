from vol_forecast.data import make_synthetic_panel
from vol_forecast.features import assert_no_future_feature_leakage
from vol_forecast.targets import add_targets


def test_features_do_not_change_when_future_rows_are_mutated():
    panel = add_targets(make_synthetic_panel(periods=120))
    assert_no_future_feature_leakage(panel, {"features": {}}, ticker="SPY", date_position=65)
