"""Realized-volatility targets and the prediction-time leakage contract.

Prediction-time contract
-------------------------
- A **feature** row indexed by date ``t`` may use information timestamped no
  later than the close of ``t``.
- A **target** row indexed by date ``t`` is the volatility *realized on ``t+1``*
  (one trading row ahead, within each ticker).
- The final observation of every ticker therefore has **no target** (NaN) and
  must be dropped before training/evaluation. See ``drop_rows_without_target``.

Targets (all indexed by ``t`` = information date, realized on ``t+1``)
--------------------------------------------------------------------
- ``target_gk_var_next``        Garman-Klass variance  (PRIMARY)
- ``target_parkinson_var_next`` Parkinson range variance  (robustness)
- ``target_sq_return_next``     squared close-to-close log return  (robustness)

Legacy columns kept for pipeline compatibility (Parkinson *volatility* and the
close-to-close return), retired once the models/metrics are switched over:
``target_parkinson_next``, ``target_log_return_next``, ``target_abs_return_next``.

Note on adjustment: Garman-Klass and Parkinson use only intraday ratios
(``H/L`` and ``C/O``). A single day's split/dividend factor scales O, H, L, C
together and cancels in those ratios, so raw and adjusted OHLC give identical
estimates. The squared-return target uses adjusted close, per the price policy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_LN2 = np.log(2.0)

# Map the configured primary/robustness name -> next-day target column.
TARGET_NAME_TO_COLUMN = {
    "garman_klass": "target_gk_var_next",
    "parkinson": "target_parkinson_var_next",
    "squared_return": "target_sq_return_next",
}

# Every next-day target column (used to keep targets out of the feature matrix).
TARGET_COLUMNS = [
    "target_gk_var_next",
    "target_parkinson_var_next",
    "target_sq_return_next",
    "target_parkinson_next",
    "target_log_return_next",
    "target_abs_return_next",
]


# ---------------------------------------------------------------------------
# Point estimators (single-day realized measures from OHLC)
# ---------------------------------------------------------------------------
def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson range-based variance: (ln(H/L))^2 / (4 ln 2)."""
    return (np.log(high / low) ** 2) / (4.0 * _LN2)


def parkinson_volatility(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson volatility = sqrt(Parkinson variance). Retained for compatibility."""
    return np.sqrt(parkinson_variance(high, low))


def garman_klass_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Garman-Klass variance: 0.5 (ln H/L)^2 - (2 ln2 - 1)(ln C/O)^2.

    Always non-negative because the high-low range dominates the open-close
    move (H >= max(O, C) and L <= min(O, C) imply |ln H/L| >= |ln C/O|).
    """
    hl = np.log(high / low)
    co = np.log(close / open_)
    return 0.5 * hl**2 - (2.0 * _LN2 - 1.0) * co**2


def squared_log_return(adj_close: pd.Series) -> pd.Series:
    """Squared close-to-close log return using adjusted close."""
    return np.log(adj_close).diff() ** 2


# ---------------------------------------------------------------------------
# Target assembly
# ---------------------------------------------------------------------------
def _per_ticker_targets(g: pd.DataFrame) -> pd.DataFrame:
    """Realized measures on day t, then shift -1 so row t holds the t+1 value."""
    # Current-day realized measures (information available through close of t).
    gk_var = garman_klass_variance(g["Open"], g["High"], g["Low"], g["Close"])
    park_var = parkinson_variance(g["High"], g["Low"])
    park_vol = np.sqrt(park_var)
    sq_ret = squared_log_return(g["Adj Close"])

    # ``realized_parkinson`` is consumed as a feature and by the baselines, so it
    # is persisted here; the other realized measures are only needed shifted.
    g["realized_parkinson"] = park_vol

    # Next-day targets: value realized on t+1, indexed at t.
    g["target_gk_var_next"] = gk_var.shift(-1)
    g["target_parkinson_var_next"] = park_var.shift(-1)
    g["target_sq_return_next"] = sq_ret.shift(-1)

    # Legacy targets (Parkinson volatility + close-to-close return).
    g["target_parkinson_next"] = park_vol.shift(-1)
    g["target_log_return_next"] = np.log(g["Adj Close"].shift(-1) / g["Adj Close"])
    g["target_abs_return_next"] = g["target_log_return_next"].abs()
    return g


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """Add realized measures and one-step-ahead targets to an OHLCV panel.

    ``panel`` must be indexed by ``['Date', 'Ticker']``.
    """
    df = panel.copy().sort_index()
    if not isinstance(df.index, pd.MultiIndex) or df.index.names != ["Date", "Ticker"]:
        raise ValueError("panel must be indexed by ['Date', 'Ticker']")

    pieces = []
    for ticker, group in df.groupby(level="Ticker", sort=False):
        g = group.droplevel("Ticker").copy()
        g = _per_ticker_targets(g)
        g["Ticker"] = ticker
        pieces.append(g.reset_index().set_index(["Date", "Ticker"]))
    return pd.concat(pieces).sort_index()


def resolve_target_column(config: dict) -> str:
    """Resolve the configured primary target to its next-day column name.

    Prefers ``config['target']['primary']`` (the spec-facing knob). Falls back to
    an explicit ``config['training']['target']`` column name for compatibility.
    """
    target_cfg = config.get("target", {}) if isinstance(config, dict) else {}
    primary = target_cfg.get("primary")
    if primary is not None:
        if primary not in TARGET_NAME_TO_COLUMN:
            raise ValueError(
                f"Unknown target primary {primary!r}; expected one of "
                f"{sorted(TARGET_NAME_TO_COLUMN)}"
            )
        return TARGET_NAME_TO_COLUMN[primary]
    training_target = config.get("training", {}).get("target")
    if training_target:
        return training_target
    return TARGET_NAME_TO_COLUMN["garman_klass"]


def drop_rows_without_target(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Enforce the contract: rows with no realized t+1 target are excluded.

    In particular this removes the final observation of every ticker.
    """
    return df[df[target_column].notna()]


# ---------------------------------------------------------------------------
# Alignment / contract assertions
# ---------------------------------------------------------------------------
def assert_target_alignment(panel_with_targets: pd.DataFrame, atol: float = 1e-12) -> None:
    """Verify every target column is exactly the t+1 realized value, and that the
    last row of each ticker has no target."""
    df = panel_with_targets.sort_index()
    for ticker, group in df.groupby(level="Ticker"):
        g = group.droplevel("Ticker")

        expected = {
            "target_gk_var_next": garman_klass_variance(
                g["Open"], g["High"], g["Low"], g["Close"]
            ).shift(-1),
            "target_parkinson_var_next": parkinson_variance(g["High"], g["Low"]).shift(-1),
            "target_sq_return_next": squared_log_return(g["Adj Close"]).shift(-1),
            "target_parkinson_next": parkinson_volatility(g["High"], g["Low"]).shift(-1),
            "target_log_return_next": np.log(g["Adj Close"].shift(-1) / g["Adj Close"]),
        }
        for col, exp in expected.items():
            if not np.allclose(g[col].dropna(), exp.dropna(), atol=atol, rtol=0):
                raise AssertionError(f"{ticker}: {col} is not the exact one-row-ahead value")
            if not np.isnan(g[col].iloc[-1]):
                raise AssertionError(f"{ticker}: last row of {col} must be NaN (no t+1 target)")
