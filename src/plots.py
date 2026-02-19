from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def prediction_vs_actual(
    df: pd.DataFrame,
    target: str,
    pred_col: str,
    path: str | Path,
    sample: int = 2500,
) -> None:
    plot_df = df[[target, pred_col]].dropna()
    if len(plot_df) > sample:
        plot_df = plot_df.sample(sample, random_state=42)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(plot_df[target], plot_df[pred_col], s=8, alpha=0.35)
    lo = min(plot_df[target].min(), plot_df[pred_col].min())
    hi = max(plot_df[target].max(), plot_df[pred_col].max())
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("Actual next-day Parkinson volatility")
    ax.set_ylabel("Predicted volatility")
    ax.set_title(f"Prediction vs. actual: {pred_col}")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def model_comparison_bar(metrics: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics.sort_values("MAE", ascending=False)["MAE"].plot(kind="barh", ax=ax, color="#356a8a")
    ax.set_xlabel("MAE")
    ax.set_title("Model comparison on held-out test set")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ablation_bar(ablation: pd.DataFrame, path: str | Path) -> None:
    if ablation.empty:
        return
    delta_col = (
        "delta_vs_full_model_MAE"
        if "delta_vs_full_model_MAE" in ablation.columns
        else "delta_MAE"
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ablation.sort_values(delta_col, ascending=True)[delta_col].plot(
        kind="barh", ax=ax, color="#7d4e57"
    )
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("MAE increase after removing group")
    ax.set_title("Feature group ablation")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
