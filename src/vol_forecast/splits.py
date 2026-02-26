from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def chronological_split(df: pd.DataFrame, config: dict) -> ChronologicalSplit:
    cfg = config["splits"] if "splits" in config else config
    dates = df.index.get_level_values("Date")
    train = df[dates <= pd.Timestamp(cfg["train_end"])]
    validation = df[
        (dates >= pd.Timestamp(cfg["validation_start"]))
        & (dates <= pd.Timestamp(cfg["validation_end"]))
    ]
    test = df[(dates >= pd.Timestamp(cfg["test_start"])) & (dates <= pd.Timestamp(cfg["test_end"]))]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(
            f"Empty split detected: train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if (
        train.index.get_level_values("Date").max()
        >= validation.index.get_level_values("Date").min()
    ):
        raise ValueError("Train period must end before validation starts")
    if validation.index.get_level_values("Date").max() >= test.index.get_level_values("Date").min():
        raise ValueError("Validation period must end before test starts")
    return ChronologicalSplit(train=train, validation=validation, test=test)


def walk_forward_folds(df: pd.DataFrame, config: dict) -> list[ChronologicalSplit]:
    cfg = config["splits"]["walk_forward"] if "splits" in config else config["walk_forward"]
    dates = pd.Index(sorted(df.index.get_level_values("Date").unique()))
    folds: list[ChronologicalSplit] = []
    start = dates.min()
    max_date = dates.max()
    while True:
        train_end = start + pd.DateOffset(years=int(cfg["train_years"])) - pd.Timedelta(days=1)
        val_start = train_end + pd.Timedelta(days=1)
        val_end = (
            val_start + pd.DateOffset(months=int(cfg["validation_months"])) - pd.Timedelta(days=1)
        )
        test_start = val_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(months=int(cfg["test_months"])) - pd.Timedelta(days=1)
        if test_start > max_date:
            break
        fold_cfg = {
            "train_end": train_end,
            "validation_start": val_start,
            "validation_end": val_end,
            "test_start": test_start,
            "test_end": min(test_end, max_date),
        }
        try:
            folds.append(chronological_split(df, fold_cfg))
        except ValueError:
            pass
        start = start + pd.DateOffset(months=int(cfg["step_months"]))
        if start >= max_date:
            break
    return folds
