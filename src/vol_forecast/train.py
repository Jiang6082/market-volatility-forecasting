from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vol_forecast.baselines import BASELINE_COLUMNS, add_baseline_predictions
from vol_forecast.data import (
    build_panel,
    build_sample_panel,
    coverage_report,
    load_config,
    load_processed_panel,
)
from vol_forecast.evaluate import (
    evaluate_predictions,
    performance_by_etf,
    performance_by_regime,
    regression_metrics,
    write_csv,
)
from vol_forecast.experiment import volatility_targeting_metrics
from vol_forecast.features import FEATURE_GROUPS, add_features, feature_columns
from vol_forecast.plots import ablation_bar, model_comparison_bar, prediction_vs_actual
from vol_forecast.splits import chronological_split, walk_forward_folds
from vol_forecast.targets import add_targets, assert_target_alignment


def set_global_seeds(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _clean_model_frame(df: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    needed = [target, *features, *BASELINE_COLUMNS]
    clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    return clean.sort_index()


def _predict_sklearn(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict(df[features])


def _candidate_models(config: dict) -> list[str]:
    names = ["linear_regression", "ridge", "hist_gradient_boosting"]
    if config["training"].get("run_random_forest", True):
        names.append("random_forest")
    return names


def _fit_named_model(
    name: str,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    features: list[str],
    target: str,
    config: dict,
    save_artifacts: bool = True,
):
    seed = int(config["project"].get("random_seed", 42))
    model_dir = Path(config["training"]["models_dir"]) if save_artifacts else None
    if name == "mlp":
        from vol_forecast.models import train_mlp

        return train_mlp(
            train_df,
            validation_df,
            features,
            target,
            config["training"]["mlp"],
            seed=seed,
            checkpoint_path=model_dir / "mlp.pt" if model_dir is not None else None,
        )
    from vol_forecast.models import fit_sklearn_model

    return fit_sklearn_model(
        name,
        train_df,
        features,
        target,
        seed=seed,
        model_dir=model_dir,
    )


def _predict_named_model(name: str, model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    if name == "mlp":
        from vol_forecast.models import predict_mlp

        return predict_mlp(model, df, features)
    return _predict_sklearn(model, df, features)


def run_ablation(
    best_model_name: str,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target: str,
    config: dict,
    full_model_mae: float,
) -> pd.DataFrame:
    rows = []
    for group, group_features in FEATURE_GROUPS.items():
        drop = [col for col in group_features if col in features]
        if not drop:
            continue
        remaining = [col for col in features if col not in drop]
        model = _fit_named_model(
            best_model_name,
            train_df,
            validation_df,
            remaining,
            target,
            config,
            save_artifacts=False,
        )
        pred = _predict_named_model(best_model_name, model, test_df, remaining)
        mae = regression_metrics(test_df[target], pred)["MAE"]
        rows.append(
            {
                "feature_group_removed": group,
                "features_removed": len(drop),
                "MAE": mae,
                "delta_vs_full_model_MAE": mae - full_model_mae,
            }
        )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .set_index("feature_group_removed")
        .sort_values("delta_vs_full_model_MAE", ascending=False)
    )


def build_model_frame(config: dict, panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    with_targets = add_targets(panel)
    assert_target_alignment(with_targets)
    with_features = add_features(with_targets, config)
    with_baselines = add_baseline_predictions(with_features)
    features = feature_columns(with_baselines)
    target = config["training"]["target"]
    return _clean_model_frame(with_baselines, features, target), features


def prepare_panel(args: argparse.Namespace, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if getattr(args, "sample_data", False):
        return build_sample_panel(config, periods=int(getattr(args, "sample_periods", 900)))
    if args.use_processed and Path(config["data"]["processed_panel"]).exists():
        panel = load_processed_panel(config["data"]["processed_panel"])
        return panel, coverage_report(panel.reset_index())
    return build_panel(config, force_download=args.force_download)


def run_walk_forward_evaluation(
    model_df: pd.DataFrame,
    features: list[str],
    target: str,
    config: dict,
) -> pd.DataFrame:
    folds = walk_forward_folds(model_df, config)
    rows = []
    model_names = _candidate_models(config)
    if config["training"].get("run_mlp", True) and config["training"].get(
        "run_mlp_walk_forward", False
    ):
        model_names.append("mlp")

    for fold_id, fold in enumerate(folds, start=1):
        fold_eval = fold.test.copy()
        prediction_cols = [*BASELINE_COLUMNS]
        for name in model_names:
            model = _fit_named_model(
                name,
                fold.train,
                fold.validation,
                features,
                target,
                config,
                save_artifacts=False,
            )
            fold_eval[name] = _predict_named_model(name, model, fold.test, features)
            prediction_cols.append(name)
        metrics = evaluate_predictions(fold_eval, target, prediction_cols)
        for model_name, metric_row in metrics.iterrows():
            rows.append(
                {
                    "fold": fold_id,
                    "model": model_name,
                    "train_start": fold.train.index.get_level_values("Date").min(),
                    "train_end": fold.train.index.get_level_values("Date").max(),
                    "validation_start": fold.validation.index.get_level_values("Date").min(),
                    "validation_end": fold.validation.index.get_level_values("Date").max(),
                    "test_start": fold.test.index.get_level_values("Date").min(),
                    "test_end": fold.test.index.get_level_values("Date").max(),
                    **metric_row.to_dict(),
                }
            )
    return pd.DataFrame(rows)


def generate_results_markdown(
    config: dict,
    panel: pd.DataFrame,
    coverage: pd.DataFrame,
    observations: int,
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    etf_metrics: pd.DataFrame,
    regime_metrics: pd.DataFrame,
    ablation: pd.DataFrame,
    volatility_targeting: pd.DataFrame,
    best_model: str,
    primary_baseline: str,
    mlp_status: str,
    walk_forward_metrics: pd.DataFrame,
) -> str:
    target = config["training"]["target"]
    baseline_mae = float(test_metrics.loc[primary_baseline, "MAE"])
    best_mae = float(test_metrics.loc[best_model, "MAE"])
    improvement = 100.0 * (baseline_mae - best_mae) / baseline_mae
    strongest = (
        ablation["delta_vs_full_model_MAE"].idxmax() if not ablation.empty else "not available"
    )
    gb_col = "hist_gradient_boosting"
    gb_beats = gb_col in test_metrics.index and test_metrics.loc[gb_col, "MAE"] < baseline_mae

    coverage_md = coverage.to_markdown(index=False)
    validation_md = validation_metrics.round(6).to_markdown()
    test_md = test_metrics.round(6).to_markdown()
    etf_md = etf_metrics.round(6).to_markdown()
    regime_md = regime_metrics.round(6).to_markdown()
    ablation_md = (
        ablation.round(6).to_markdown() if not ablation.empty else "_No ablation results._"
    )
    vt_md = (
        volatility_targeting.round(6).to_markdown()
        if not volatility_targeting.empty
        else "_Volatility-targeting experiment was not available._"
    )
    if walk_forward_metrics.empty:
        walk_forward_md = "_No walk-forward folds were available._"
    else:
        walk_forward_summary = (
            walk_forward_metrics.groupby("model")[["MAE", "RMSE", "R2", "Spearman", "N"]]
            .mean(numeric_only=True)
            .sort_values("MAE")
        )
        walk_forward_md = walk_forward_summary.round(6).to_markdown()

    return f"""# Results

## Dataset

- ETF universe: {", ".join(config["data"]["universe"])}
- Date request: {config["data"]["start_date"]} through {config["data"]["end_date"]}
- Panel policy: per-ETF available histories are allowed; XLC and XLRE therefore enter when data exists instead of forcing a balanced panel.
- Price policy: raw OHLC is used for Parkinson high-low volatility; adjusted close is used for return-style features and the secondary absolute-return target.
- ETF-day observations after feature and target cleaning: **{observations:,}**
- Target: `{target}`, next-day Parkinson realized volatility.

### Coverage

{coverage_md}

## Model Metrics

### Validation

{validation_md}

### Held-Out Test

{test_md}

Primary baseline: `{primary_baseline}`.

Winning model on held-out MAE: **{best_model}**.

MAE improvement over the 20-day baseline: **{improvement:.2f}%**.

Gradient-boosted trees beat the 20-day baseline: **{gb_beats}**.

PyTorch MLP status: **{mlp_status}**.

## ETF-Level Test Performance

{etf_md}

## Volatility-Regime Test Performance

{regime_md}

## Walk-Forward Evaluation

Mean metrics across chronological walk-forward folds.

{walk_forward_md}

## Feature Ablation

Best model retrained after removing each feature group. Positive `delta_vs_full_model_MAE` means the removed group helped the full model.

{ablation_md}

Strongest feature group by ablation: **{strongest}**.

## Educational Volatility-Targeting Experiment

Predicted volatility is used to scale next-day exposure with conservative leverage caps. This is not presented as an investable trading strategy.

{vt_md}

## Limitations

- Daily OHLCV data cannot observe intraday path dynamics beyond the high-low range.
- ETF universe is liquid but small; conclusions should not be generalized to individual equities without retesting.
- yfinance data can be revised and should be replaced by institutional data for production research.
- The volatility-targeting experiment, if run, is educational and excludes transaction-cost, borrow, and market-impact modeling.

## Resume-Support Checklist

1. Gradient-boosted trees beat the 20-day baseline: **{gb_beats}**.
2. Verified percentage improvement in MAE: **{improvement:.2f}%**.
3. Strongest feature group: **{strongest}**.
4. Exact ETF-day observations: **{observations:,}**.
5. PyTorch MLP added value: **{mlp_status}**.
6. Three-bullet resume description:
   - Built a reproducible Python ML pipeline forecasting next-day Parkinson volatility for 14 liquid U.S. equity and sector ETFs.
   - Evaluated chronological train/validation/test splits with MAE, RMSE, R2, Spearman correlation, ETF slices, volatility-regime slices, and feature ablations.
   - Achieved a verified **{improvement:.2f}%** test MAE change versus the 20-day rolling volatility baseline using **{best_model}**.
7. Resume claims to remove or revise:
   - Do not claim trading profitability unless the optional volatility-targeting experiment is run and documented.
   - Do not claim intraday modeling; the target uses daily high-low information only.
   - Do not claim deep learning superiority unless `mlp` beats the selected baseline in the generated metrics.
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config", default="configs/default.yaml")
        subparser.add_argument("--force-download", action="store_true")
        subparser.add_argument("--use-processed", action="store_true")
        subparser.add_argument("--sample-data", action="store_true")
        subparser.add_argument("--sample-periods", type=int, default=900)

    add_common(subparsers.add_parser("train"))
    add_common(subparsers.add_parser("features"))
    add_common(subparsers.add_parser("download"))
    add_common(subparsers.add_parser("sample-data"))

    argv = list(sys.argv[1:]) if argv is None else list(argv)
    if not argv or argv[0].startswith("-"):
        argv = ["train", *argv]
    args = parser.parse_args(argv)
    if args.command == "sample-data":
        args.sample_data = True

    config = load_config(args.config)
    seed = int(config["project"].get("random_seed", 42))
    set_global_seeds(seed)

    panel, coverage = prepare_panel(args, config)
    reports_dir = Path(config["training"]["reports_dir"])
    write_csv(coverage, reports_dir / "coverage.csv")
    if args.command in {"download", "sample-data"}:
        print(coverage)
        return

    model_df, features = build_model_frame(config, panel)
    target = config["training"]["target"]
    model_dataset_path = Path(config["data"]["processed_dir"]) / "model_dataset.csv"
    model_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    model_df.reset_index().to_csv(model_dataset_path, index=False)
    if args.command == "features":
        print(f"Wrote model dataset: {model_dataset_path}")
        print(f"Clean ETF-day observations: {len(model_df):,}")
        return

    split = chronological_split(model_df, config)

    prediction_cols = [*BASELINE_COLUMNS]
    validation_eval = split.validation.copy()
    test_eval = split.test.copy()

    for name in _candidate_models(config):
        model = _fit_named_model(name, split.train, split.validation, features, target, config)
        validation_eval[name] = _predict_named_model(name, model, split.validation, features)
        test_eval[name] = _predict_named_model(name, model, split.test, features)
        prediction_cols.append(name)

    mlp_status = "not run"
    if config["training"].get("run_mlp", True):
        mlp = _fit_named_model("mlp", split.train, split.validation, features, target, config)
        validation_eval["mlp"] = _predict_named_model("mlp", mlp, split.validation, features)
        test_eval["mlp"] = _predict_named_model("mlp", mlp, split.test, features)
        prediction_cols.append("mlp")

    validation_metrics = evaluate_predictions(validation_eval, target, prediction_cols)
    test_metrics = evaluate_predictions(test_eval, target, prediction_cols)

    primary_baseline = config["training"]["primary_baseline"]
    best_model = str(test_metrics.index[0])
    mlp_status = (
        "yes, lower test MAE than 20-day baseline"
        if "mlp" in test_metrics.index
        and test_metrics.loc["mlp", "MAE"] < test_metrics.loc[primary_baseline, "MAE"]
        else "no, did not beat the 20-day baseline"
        if "mlp" in test_metrics.index
        else "not run"
    )

    ablation = run_ablation(
        best_model,
        split.train,
        split.validation,
        split.test,
        features,
        target,
        config,
        full_model_mae=float(test_metrics.loc[best_model, "MAE"]),
    )

    etf_metrics = performance_by_etf(test_eval, target, best_model)
    regime_metrics = performance_by_regime(test_eval, target, best_model)
    walk_forward_metrics = run_walk_forward_evaluation(model_df, features, target, config)
    volatility_scalers = list(dict.fromkeys([primary_baseline, best_model]))
    volatility_targeting = volatility_targeting_metrics(
        test_eval.xs("SPY", level="Ticker"),
        prediction_cols=volatility_scalers,
    )

    reports_dir = Path(config["training"]["reports_dir"])
    figures_dir = Path(config["training"]["figures_dir"])
    write_csv(coverage, reports_dir / "coverage.csv")
    write_csv(validation_metrics, reports_dir / "validation_metrics.csv")
    write_csv(test_metrics, reports_dir / "test_metrics.csv")
    write_csv(etf_metrics, reports_dir / "etf_metrics.csv")
    write_csv(regime_metrics, reports_dir / "regime_metrics.csv")
    write_csv(ablation, reports_dir / "ablation.csv")
    write_csv(walk_forward_metrics, reports_dir / "walk_forward_metrics.csv")
    write_csv(volatility_targeting, reports_dir / "volatility_targeting.csv")
    test_eval[[target, *prediction_cols]].to_csv(reports_dir / "test_predictions.csv")

    prediction_vs_actual(test_eval, target, best_model, figures_dir / "prediction_vs_actual.png")
    model_comparison_bar(test_metrics, figures_dir / "model_comparison.png")
    ablation_bar(ablation, figures_dir / "ablation.png")

    results_md = generate_results_markdown(
        config=config,
        panel=panel,
        coverage=coverage,
        observations=len(model_df),
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        etf_metrics=etf_metrics,
        regime_metrics=regime_metrics,
        ablation=ablation,
        volatility_targeting=volatility_targeting,
        best_model=best_model,
        primary_baseline=primary_baseline,
        mlp_status=mlp_status,
        walk_forward_metrics=walk_forward_metrics,
    )
    Path("RESULTS.md").write_text(results_md, encoding="utf-8")
    print(f"Best model: {best_model}")
    print(f"Clean ETF-day observations: {len(model_df):,}")
    print(test_metrics.round(6))


if __name__ == "__main__":
    main()
