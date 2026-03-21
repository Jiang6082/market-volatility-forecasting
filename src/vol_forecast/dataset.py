"""Assemble the leakage-safe modelling frame (targets + features + target).

Loads the processed OHLCV panel (Parquet if available, else CSV, else builds it
from raw), attaches targets and features, selects the configured primary target,
and drops rows without a full feature vector or a next-day target (which removes
each ticker's warm-up and final rows).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vol_forecast.data import build_panel, load_processed_panel
from vol_forecast.features import add_features, feature_columns
from vol_forecast.targets import add_targets, drop_rows_without_target, resolve_target_column


def load_or_build_panel(config: dict, force: bool = False) -> pd.DataFrame:
    data_cfg = config["data"]
    parquet = data_cfg.get("processed_parquet")
    csv = data_cfg.get("processed_panel")
    if not force and parquet and Path(parquet).exists():
        return load_processed_panel(parquet)
    if not force and csv and Path(csv).exists():
        return load_processed_panel(csv)
    panel, _ = build_panel(config)
    return panel


def build_model_frame(config: dict, force: bool = False) -> tuple[pd.DataFrame, list[str], str]:
    panel = load_or_build_panel(config, force=force)
    with_targets = add_targets(panel)
    featured = add_features(with_targets, config)
    features = feature_columns(featured)
    target_col = resolve_target_column(config)

    clean = featured.replace([np.inf, -np.inf], np.nan).dropna(subset=[*features, target_col])
    clean = drop_rows_without_target(clean, target_col)
    return clean.sort_index(), features, target_col
