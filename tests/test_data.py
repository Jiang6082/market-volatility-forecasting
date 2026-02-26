from vol_forecast.data import build_sample_panel, coverage_report, load_config, make_synthetic_panel


def test_coverage_report_includes_expected_business_day_fields():
    panel = make_synthetic_panel(periods=20)
    report = coverage_report(panel.reset_index())
    assert {"expected_business_days", "coverage_pct"}.issubset(report.columns)
    assert (report["coverage_pct"] == 1.0).all()


def test_build_sample_panel_uses_config_universe(tmp_path):
    config = load_config("configs/default.yaml")
    config["data"]["universe"] = ["SPY", "XLF", "XLK"]
    config["data"]["sample_panel"] = str(tmp_path / "sample_panel.csv")
    panel, report = build_sample_panel(config, periods=30)
    assert set(panel.index.get_level_values("Ticker")) == {"SPY", "XLF", "XLK"}
    assert len(report) == 3
