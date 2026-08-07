"""Expanding-window walk-forward backtest.

For every fold and every enabled model: fit on the fold's training slice
(validation available for selection), predict the fold's test slice, and collect
one strictly-positive variance forecast per test row. Saves per-row predictions
(the artifact the evaluation phase consumes) plus a first benchmark table.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vol_forecast.dataset import build_model_frame
from vol_forecast.metrics import all_metrics, metrics_by_group
from vol_forecast.models import build_models
from vol_forecast.splits import expanding_walk_forward_splits, fold_audit_table

# Context columns carried alongside predictions for later slicing.
_REGIME_COL = "har_monthly"  # trailing 22-day realized variance (regime proxy)
_CONTEXT_COLS = {"y_true", "regime_vol", "fold_id", "year"}


def _add_ensemble(block: pd.DataFrame, config: dict) -> None:
    """Add a geometric-mean ensemble of configured member models, in place."""
    ens_cfg = config.get("models", {}).get("ensemble", {})
    members = [m for m in ens_cfg.get("members", ["ridge", "gbrt", "mlp"]) if m in block.columns]
    if len(members) >= 2:
        floor = float(config.get("target", {}).get("positive_floor", 1e-12))
        logs = np.log(np.clip(block[members].to_numpy(dtype=float), floor, None))
        block["ensemble"] = np.exp(logs.mean(axis=1))


def model_columns(predictions: pd.DataFrame) -> list[str]:
    return [c for c in predictions.columns if c not in _CONTEXT_COLS]


def _artifact_hash(model) -> str:
    """SHA-256 of the fitted model's serialized bytes (run provenance)."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def walk_forward_predict(
    model_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    config: dict,
    collect_runs: list | None = None,
) -> pd.DataFrame:
    """Fit each model per fold and collect one positive variance forecast per row.

    If ``collect_runs`` is provided, one provenance record per (fold, model) is
    appended: hyperparameters, validation loss, seed, feature count, train dates,
    and the fitted-model artifact hash.
    """
    folds = expanding_walk_forward_splits(model_df, config)
    if not folds:
        raise RuntimeError("No walk-forward folds were generated; check splits.expanding config.")

    records: list[pd.DataFrame] = []
    for fold in folds:
        block = fold.test[[target_col, _REGIME_COL]].copy()
        block.columns = ["y_true", "regime_vol"]
        block["fold_id"] = fold.fold_id
        for name, model in build_models(config):  # fresh instances per fold
            model.fit(fold.train, fold.validation, features, target_col, config)
            block[name] = model.predict(fold.test, features)
            if collect_runs is not None:
                info = getattr(model, "run_info", {}) or {}
                collect_runs.append(
                    {
                        "fold_id": fold.fold_id,
                        "model": name,
                        "train_start": fold.boundaries["train_start"],
                        "train_end": fold.boundaries["train_end"],
                        "n_features": len(features),
                        "seed": info.get("seed"),
                        "validation_qlike": info.get("validation_qlike"),
                        "hyperparams": json.dumps(info.get("best_params"))
                        if info.get("best_params") is not None
                        else "",
                        "artifact_sha256": _artifact_hash(model),
                    }
                )
        _add_ensemble(block, config)
        records.append(block)

    predictions = pd.concat(records).sort_index()
    predictions["year"] = predictions.index.get_level_values("Date").year
    return predictions


def run_walk_forward(config: dict, force: bool = False) -> dict:
    model_df, features, target_col = build_model_frame(config, force=force)
    runs: list = []
    predictions = walk_forward_predict(model_df, features, target_col, config, collect_runs=runs)
    model_names = model_columns(predictions)  # includes garch/egarch/ensemble if present
    folds = expanding_walk_forward_splits(model_df, config)

    # Benchmark tables (overall + per ticker), ranked by QLIKE.
    overall = pd.DataFrame(
        {name: all_metrics(predictions["y_true"], predictions[name]) for name in model_names}
    ).T.sort_values("QLIKE")

    by_ticker = {}
    for name in model_names:
        m = metrics_by_group(predictions.reset_index(), "y_true", name, "Ticker")
        by_ticker[name] = m["QLIKE"]
    by_ticker_qlike = pd.DataFrame(by_ticker)

    audit = fold_audit_table(folds)

    return {
        "predictions": predictions,
        "benchmark_overall": overall,
        "benchmark_by_ticker_qlike": by_ticker_qlike,
        "fold_audit": audit,
        "model_runs": pd.DataFrame(runs),
        "model_names": model_names,
        "target_col": target_col,
        "features": features,
    }


def save_outputs(results: dict, config: dict) -> dict[str, Path]:
    reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    preds_path = reports_dir / "predictions.parquet"
    results["predictions"].reset_index().to_parquet(preds_path, index=False)
    paths["predictions"] = preds_path

    for key, name in [
        ("benchmark_overall", "benchmark_overall.csv"),
        ("benchmark_by_ticker_qlike", "benchmark_by_ticker_qlike.csv"),
        ("fold_audit", "fold_audit.csv"),
    ]:
        p = reports_dir / name
        results[key].to_csv(p)
        paths[key] = p

    runs_path = reports_dir / "model_runs.csv"
    results["model_runs"].to_csv(runs_path, index=False)
    paths["model_runs"] = runs_path
    return paths


def main(config: dict, force: bool = False) -> dict:
    from vol_forecast.tracking import log_backtest

    results = run_walk_forward(config, force=force)
    paths = save_outputs(results, config)
    if log_backtest(config, results):
        print("Logged run to MLflow.")
    print(f"Folds: {len(results['fold_audit'])} | models: {results['model_names']}")
    print("\nWalk-forward benchmark (QLIKE / RMSE / MAE), best first:")
    print(results["benchmark_overall"].round(6).to_string())
    print(f"\nSaved: {', '.join(str(p) for p in paths.values())}")
    return results
