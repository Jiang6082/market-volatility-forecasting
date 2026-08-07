"""Optional MLflow experiment tracking (Phase 15).

A thin, dependency-optional shim: if ``tracking.enabled`` is set in the config
and ``mlflow`` is installed, a backtest run's parameters, metrics, and table
artifacts are logged to MLflow; otherwise every call is a no-op. This keeps
MLflow an optional extra and the pipeline runnable without it.
"""

from __future__ import annotations

from pathlib import Path


def _mlflow_if_enabled(config: dict):
    if not config.get("tracking", {}).get("enabled", False):
        return None
    try:
        import mlflow
    except ImportError:  # pragma: no cover - only when mlflow missing
        print("[tracking] tracking.enabled is true but mlflow is not installed; skipping.")
        return None
    return mlflow


def log_backtest(config: dict, results: dict) -> bool:
    """Log a backtest to MLflow if enabled+available. Returns True if logged."""
    mlflow = _mlflow_if_enabled(config)
    if mlflow is None:
        return False

    tcfg = config.get("tracking", {})
    if tcfg.get("tracking_uri"):
        mlflow.set_tracking_uri(tcfg["tracking_uri"])
    mlflow.set_experiment(tcfg.get("experiment", "vol-forecast"))

    overall = results.get("benchmark_overall")
    with mlflow.start_run():
        mlflow.log_param("target", config.get("target", {}).get("primary"))
        mlflow.log_param("models", ",".join(results.get("model_names", [])))
        mlflow.log_param(
            "refit_test_months", config.get("splits", {}).get("expanding", {}).get("test_months")
        )
        if overall is not None:
            for model, row in overall.iterrows():
                for metric in ("QLIKE", "RMSE", "MAE", "Spearman"):
                    if metric in row:
                        mlflow.log_metric(f"{model}_{metric}", float(row[metric]))
        reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
        tables_dir = reports_dir / "tables"
        if tables_dir.exists():
            mlflow.log_artifacts(str(tables_dir), artifact_path="tables")
    return True
