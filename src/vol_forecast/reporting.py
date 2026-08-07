"""Reporting: figures, permutation importance, tables, and RESULTS.md (Phase 8).

Consumes the saved predictions (via ``evaluation``) and the model frame (only
for permutation importance, which needs a fitted tree model). Writes CSV+LaTeX
tables to ``reports/tables`` and PNG figures to ``reports/figures``, then
regenerates RESULTS.md from the freshly computed numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vol_forecast import evaluation as ev  # noqa: E402
from vol_forecast import mcs as mcs_mod  # noqa: E402
from vol_forecast import probabilistic as prob  # noqa: E402
from vol_forecast.dataset import build_model_frame  # noqa: E402
from vol_forecast.features import FEATURE_GROUPS  # noqa: E402
from vol_forecast.metrics import all_metrics, qlike_series  # noqa: E402
from vol_forecast.models.boosting import GBRTModel  # noqa: E402
from vol_forecast.splits import expanding_walk_forward_splits  # noqa: E402


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_predicted_vs_realized(preds: pd.DataFrame, model: str, path: Path, sample: int = 4000):
    df = preds[["y_true", model]].dropna()
    if len(df) > sample:
        df = df.sample(sample, random_state=0)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df["y_true"], df[model], s=4, alpha=0.3)
    lims = [max(1e-10, df.min().min()), df.max().max()]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="Realized variance", ylabel="Predicted variance")
    ax.set_title(f"Predicted vs realized — {model}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_cumulative_loss_diff(preds: pd.DataFrame, model: str, benchmark: str, path: Path):
    lm = pd.Series(qlike_series(preds["y_true"], preds[model]), index=preds.index)
    lb = pd.Series(qlike_series(preds["y_true"], preds[benchmark]), index=preds.index)
    diff = (lm - lb).groupby(level="Date").mean().sort_index().cumsum()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(diff.index, diff.to_numpy())
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Date", ylabel=f"cum. QLIKE({model}) - QLIKE({benchmark})")
    ax.set_title(f"Cumulative loss difference: {model} vs {benchmark} (below 0 = {model} better)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_calibration_deciles(preds: pd.DataFrame, model: str, path: Path, deciles: int = 10):
    df = preds[["y_true", model]].dropna().copy()
    df["decile"] = pd.qcut(df[model].rank(method="first"), deciles, labels=False)
    grp = df.groupby("decile").agg(pred=(model, "mean"), realized=("y_true", "mean"))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(np.sqrt(grp["pred"]), np.sqrt(grp["realized"]), "o-")
    lims = [0, float(np.sqrt(grp[["pred", "realized"]].max().max()))]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set(xlabel="Mean predicted vol (decile)", ylabel="Mean realized vol (decile)")
    ax.set_title(f"Calibration by predicted-vol decile — {model}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_permutation_importance(imp: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp_sorted = imp.sort_values("qlike_increase")
    ax.barh(imp_sorted.index, imp_sorted["qlike_increase"])
    ax.set(xlabel="QLIKE increase when permuted", title="GBRT permutation importance (by group)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Permutation importance (needs a fitted tree model)
# ---------------------------------------------------------------------------
def permutation_importance_gbrt(config: dict, seed: int = 0) -> pd.DataFrame:
    """Group-level permutation importance for the GBRT model on the last fold.

    Fits GBRT on the final fold's training slice, then measures the QLIKE
    increase on its test slice when each feature group is shuffled.
    """
    model_df, features, target_col = build_model_frame(config)
    folds = expanding_walk_forward_splits(model_df, config)
    fold = folds[-1]
    gbrt = GBRTModel(
        grid=config.get("models", {}).get("gbrt", {}).get("grid"),
        l2=config.get("models", {}).get("gbrt", {}).get("l2_regularization", 0.0),
        seed=int(config.get("project", {}).get("random_seed", 0)),
    )
    gbrt.fit(fold.train, fold.validation, features, target_col, config)
    test = fold.test.copy()
    base = all_metrics(test[target_col], gbrt.predict(test, features))["QLIKE"]

    rng = np.random.default_rng(seed)
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        cols = [c for c in cols if c in features]
        if not cols:
            continue
        permuted = test.copy()
        perm_idx = rng.permutation(len(permuted))
        permuted[cols] = permuted[cols].to_numpy()[perm_idx]
        score = all_metrics(test[target_col], gbrt.predict(permuted, features))["QLIKE"]
        rows.append({"group": group, "qlike_increase": score - base, "n_features": len(cols)})
    return pd.DataFrame(rows).set_index("group").sort_values("qlike_increase", ascending=False)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _save_table(df: pd.DataFrame, tables_dir: Path, name: str) -> None:
    df.to_csv(tables_dir / f"{name}.csv")
    try:
        (tables_dir / f"{name}.tex").write_text(df.round(6).to_latex(), encoding="utf-8")
    except Exception:  # pragma: no cover - LaTeX export is best-effort
        pass


def run_evaluation(config: dict) -> dict:
    reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
    tables_dir = reports_dir / "tables"
    figures_dir = Path(config.get("training", {}).get("figures_dir", "reports/figures"))
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    preds = ev.load_predictions(str(reports_dir / "predictions.parquet"))
    models = ev.model_columns(preds)

    overall = ev.overall_table(preds, models)
    boot = ev.bootstrap_qlike_cis(
        preds, models, n_boot=config.get("reporting", {}).get("bootstrap_samples", 1000)
    )
    per_ticker = ev.by_ticker(preds, models)
    per_year = ev.by_year(preds, models)
    per_regime = ev.by_regime(preds, models)
    dm = ev.dm_table(preds, models)
    best = str(overall.index[0])
    spikes = ev.spike_residuals(preds, best)

    _save_table(overall, tables_dir, "metrics_overall")
    _save_table(boot, tables_dir, "ranking_bootstrap_ci")
    _save_table(per_ticker, tables_dir, "qlike_by_ticker")
    _save_table(per_year, tables_dir, "qlike_by_year")
    _save_table(per_regime, tables_dir, "qlike_by_regime")
    _save_table(dm, tables_dir, "diebold_mariano")

    prob_tbl = prob.probabilistic_table(preds, models)
    _save_table(prob_tbl, tables_dir, "probabilistic")

    rcfg = config.get("reporting", {})
    mcs_tbl = mcs_mod.model_confidence_set(
        mcs_mod.losses_by_date(preds, models),
        alpha=rcfg.get("mcs_alpha", 0.10),
        n_boot=rcfg.get("mcs_bootstrap", 1000),
    )
    _save_table(mcs_tbl, tables_dir, "model_confidence_set")

    perm = permutation_importance_gbrt(config) if "gbrt" in models else pd.DataFrame()
    if not perm.empty:
        _save_table(perm, tables_dir, "permutation_importance_gbrt")
        fig_permutation_importance(perm, figures_dir / "permutation_importance.png")

    fig_predicted_vs_realized(preds, best, figures_dir / "prediction_vs_actual.png")
    fig_calibration_deciles(preds, best, figures_dir / "calibration.png")
    benchmark = "persistence" if "persistence" in models else models[-1]
    fig_cumulative_loss_diff(preds, best, benchmark, figures_dir / "cumulative_loss_diff.png")

    results_md = generate_results_markdown(
        config,
        preds,
        models,
        overall,
        boot,
        per_year,
        per_regime,
        dm,
        perm,
        spikes,
        best,
        prob_tbl,
        mcs_tbl,
    )
    Path("RESULTS.md").write_text(results_md, encoding="utf-8")

    return {
        "overall": overall,
        "bootstrap": boot,
        "by_ticker": per_ticker,
        "by_year": per_year,
        "by_regime": per_regime,
        "diebold_mariano": dm,
        "probabilistic": prob_tbl,
        "model_confidence_set": mcs_tbl,
        "permutation_importance": perm,
        "spikes": spikes,
        "best_model": best,
    }


def generate_results_markdown(
    config,
    preds,
    models,
    overall,
    boot,
    per_year,
    per_regime,
    dm,
    perm,
    spikes,
    best,
    prob_tbl=None,
    mcs_tbl=None,
) -> str:
    n_obs = len(preds)
    tickers = sorted(preds.index.get_level_values("Ticker").unique())
    date_min = preds.index.get_level_values("Date").min().date()
    date_max = preds.index.get_level_values("Date").max().date()
    strongest = perm.index[0] if not perm.empty else "n/a"
    prob_md = (
        prob_tbl.round(6).to_markdown()
        if prob_tbl is not None and not prob_tbl.empty
        else "_Not computed._"
    )
    if mcs_tbl is not None and not mcs_tbl.empty:
        in_set = [m for m in mcs_tbl.index if bool(mcs_tbl.loc[m, "in_mcs"])]
        mcs_md = mcs_tbl.round(6).to_markdown()
        mcs_members = ", ".join(in_set) if in_set else "(none)"
    else:
        mcs_md = "_Not computed._"
        mcs_members = "n/a"
    horizon_path = Path("reports/tables/qlike_by_horizon.csv")
    if horizon_path.exists():
        horizon_md = pd.read_csv(horizon_path, index_col=0).round(6).to_markdown()
    else:
        horizon_md = "_Run `python scripts/multi_horizon.py` to generate._"
    return f"""# Results

_All numbers below are generated by `python scripts/build_report.py` from the
frozen predictions in `reports/predictions.parquet`. Do not edit by hand._

## Dataset & protocol

- Universe: {", ".join(tickers)}
- Out-of-sample rows evaluated: **{n_obs:,}** ({date_min} to {date_max})
- Primary target: **next-day Garman-Klass variance** (`{config.get("target", {}).get("primary")}`),
  modelled in log-variance space.
- Protocol: expanding-window walk-forward, quarterly refit, out-of-sample from 2020.
- Primary metric: **QLIKE** (lower is better). RMSE/MAE/Spearman are secondary.

## Overall out-of-sample metrics (ranked by QLIKE)

{overall.round(6).to_markdown()}

Best model on QLIKE: **{best}**.

## Ranking with bootstrap 95% CIs (mean QLIKE)

{boot.round(6).to_markdown()}

## QLIKE by calendar year

{per_year.round(6).to_markdown()}

## QLIKE by trailing-volatility regime

{per_regime.round(6).to_markdown()}

## Diebold-Mariano vs persistence and HAR

A negative statistic with small p-value means the model's QLIKE is significantly
lower than the benchmark's.

{dm.round(4).to_markdown()}

## Model Confidence Set (Hansen et al. 2011)

Corrects for multiple comparisons: the set of models that cannot be
distinguished from the best at the 90% level (T_max elimination, moving-block
bootstrap over dates). Models in the 90% MCS: **{mcs_members}**.

{mcs_md}

## GBRT permutation importance (group level)

Strongest feature group by QLIKE increase when permuted: **{strongest}**.

{perm.round(6).to_markdown() if not perm.empty else "_GBRT not enabled._"}

## Error behaviour during volatility spikes (best model)

- QLIKE on top-5% highest-vol days: **{spikes["spike_qlike"]:.6f}**
- QLIKE on calmer days: **{spikes["calm_qlike"]:.6f}**
- Mean (predicted - realized) variance on spike days: **{spikes["spike_bias_mean_pred_minus_true"]:.3e}**

## Probabilistic forecasts (CRPS + interval coverage)

Each point forecast is turned into a log-normal predictive (log-variance
Gaussian with spread calibrated from the model's log residuals). CRPS is on the
log-variance scale (lower is better); coverage is the empirical hit-rate of the
90% central interval (calibration diagnostic).

{prob_md}

## Multi-horizon (mean daily variance over the next h days)

{horizon_md}

## Figures

- `reports/figures/prediction_vs_actual.png`
- `reports/figures/calibration.png`
- `reports/figures/cumulative_loss_diff.png`
- `reports/figures/permutation_importance.png`

## Integrity notes

- No random train/test split is used anywhere; evaluation is strictly
  out-of-sample under an expanding walk-forward.
- Predictions are strictly positive (log-variance parameterisation) and bounded
  to a generous multiple of the observed training-variance range.
"""
