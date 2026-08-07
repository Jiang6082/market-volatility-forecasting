"""Phase 15: MLflow tracking shim is a safe no-op when disabled/unavailable."""

from __future__ import annotations

from vol_forecast.tracking import log_backtest


def test_tracking_disabled_is_noop():
    assert log_backtest({"tracking": {"enabled": False}}, {}) is False
    assert log_backtest({}, {}) is False


def test_tracking_enabled_without_mlflow_is_graceful():
    # mlflow is an optional extra; if absent, enabling tracking must not crash.
    try:
        import mlflow  # noqa: F401

        pytest_skip = True
    except ImportError:
        pytest_skip = False
    if not pytest_skip:
        assert log_backtest({"tracking": {"enabled": True}}, {"model_names": []}) is False
