"""Chronological splitting: fixed train/val/test and expanding walk-forward.

The project's headline protocol is :func:`expanding_walk_forward_splits`: an
expanding training window, a rolling validation window immediately before each
test window, and contiguous non-overlapping test windows. There is never any
random shuffling, and a fold's training data never includes its test period.

Fold-local preprocessing (imputers, scalers) is fit **only** on each fold's
training slice via :func:`fit_fold_preprocessor`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fixed three-way chronological split (retained; used by the legacy pipeline)
# ---------------------------------------------------------------------------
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
    """Legacy rolling-window walk-forward (kept for backward compatibility)."""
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


# ---------------------------------------------------------------------------
# Expanding-window walk-forward (headline protocol)
# ---------------------------------------------------------------------------
def _expanding_cfg(config: dict) -> dict:
    splits = config["splits"] if "splits" in config else config
    return splits.get("expanding", splits)


def _slice(
    df: pd.DataFrame, dates: pd.Index, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    return df[(dates >= start) & (dates <= end)]


def expanding_walk_forward_splits(df: pd.DataFrame, config: dict) -> list[WalkForwardFold]:
    """Generate expanding-window folds.

    For each contiguous test window starting at ``eval_start``:
    - ``test``       = [test_start, test_end]  (length ``test_months``)
    - ``validation`` = the ``validation_months`` immediately before the test
                       window (minus any ``embargo_days``)
    - ``train``      = everything from ``train_start`` up to the validation start
                       (expanding: the train window grows fold over fold)
    """
    cfg = _expanding_cfg(config)
    dates = df.index.get_level_values("Date")
    unique_dates = pd.Index(sorted(dates.unique()))
    if unique_dates.empty:
        return []

    data_start = unique_dates.min()
    data_end = unique_dates.max()
    train_start = pd.Timestamp(cfg.get("train_start", data_start))
    eval_start = pd.Timestamp(cfg.get("eval_start", "2020-01-01"))
    eval_end = pd.Timestamp(cfg.get("eval_end", data_end))
    val_months = int(cfg.get("validation_months", 12))
    test_months = int(cfg.get("test_months", 3))
    step_months = int(cfg.get("step_months", test_months))
    embargo = pd.Timedelta(days=int(cfg.get("embargo_days", 0)))

    folds: list[WalkForwardFold] = []
    fold_id = 0
    test_start = eval_start
    while test_start <= eval_end:
        test_end = min(
            test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1), eval_end
        )
        val_start = test_start - pd.DateOffset(months=val_months)
        val_end = test_start - pd.Timedelta(days=1) - embargo
        train_end = val_start - pd.Timedelta(days=1)

        train = _slice(df, dates, train_start, train_end)
        validation = _slice(df, dates, val_start, val_end)
        test = _slice(df, dates, test_start, test_end)

        if len(train) and len(validation) and len(test):
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train=train,
                    validation=validation,
                    test=test,
                    boundaries={
                        "train_start": train_start,
                        "train_end": train_end,
                        "validation_start": val_start,
                        "validation_end": val_end,
                        "test_start": test_start,
                        "test_end": test_end,
                    },
                )
            )
            fold_id += 1
        test_start = test_start + pd.DateOffset(months=step_months)

    assert_walk_forward_valid(folds)
    return folds


def assert_walk_forward_valid(folds: list[WalkForwardFold]) -> None:
    """Verify chronological order within folds and non-overlapping test windows."""
    prev_test_end: pd.Timestamp | None = None
    for fold in folds:
        tr = fold.train.index.get_level_values("Date")
        va = fold.validation.index.get_level_values("Date")
        te = fold.test.index.get_level_values("Date")
        if not tr.max() < va.min():
            raise AssertionError(f"fold {fold.fold_id}: train overlaps/after validation")
        if not va.max() < te.min():
            raise AssertionError(f"fold {fold.fold_id}: validation overlaps/after test")
        # Training data must never include the test period.
        if tr.max() >= te.min():
            raise AssertionError(f"fold {fold.fold_id}: train overlaps test")
        if prev_test_end is not None and te.min() <= prev_test_end:
            raise AssertionError(
                f"fold {fold.fold_id}: test window overlaps a previous test window"
            )
        prev_test_end = te.max()


def fold_audit_table(folds: list[WalkForwardFold]) -> pd.DataFrame:
    """Per-fold date boundaries and row counts (the audit trail)."""
    rows = []
    for fold in folds:
        b = fold.boundaries
        rows.append(
            {
                "fold_id": fold.fold_id,
                "train_start": b["train_start"],
                "train_end": b["train_end"],
                "n_train": len(fold.train),
                "validation_start": b["validation_start"],
                "validation_end": b["validation_end"],
                "n_validation": len(fold.validation),
                "test_start": b["test_start"],
                "test_end": b["test_end"],
                "n_test": len(fold.test),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fold-local preprocessing (fit on the training slice only)
# ---------------------------------------------------------------------------
def make_preprocessor() -> Pipeline:
    """Median imputation + standardization, to be fit on training data only."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )


def fit_fold_preprocessor(
    fold: WalkForwardFold | ChronologicalSplit, features: list[str]
) -> tuple[Pipeline, dict]:
    """Fit the preprocessor on ``fold.train`` only and transform all slices.

    Returns the fitted pipeline and a dict of transformed feature matrices for
    ``train`` / ``validation`` / ``test``. Nothing from validation or test is
    ever seen during ``fit``.
    """
    pre = make_preprocessor()
    x_train = pre.fit_transform(fold.train[features])
    transformed = {
        "train": x_train,
        "validation": pre.transform(fold.validation[features]),
        "test": pre.transform(fold.test[features]),
    }
    return pre, transformed
