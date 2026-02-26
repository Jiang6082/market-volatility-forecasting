from __future__ import annotations

import numpy as np
import pandas as pd


def parkinson_volatility(high: pd.Series, low: pd.Series) -> pd.Series:
    return np.sqrt((np.log(high / low) ** 2) / (4.0 * np.log(2.0)))


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """Add one-step-ahead targets to a Date/Ticker indexed OHLCV panel."""
    df = panel.copy().sort_index()
    if not isinstance(df.index, pd.MultiIndex) or df.index.names != ["Date", "Ticker"]:
        raise ValueError("panel must be indexed by ['Date', 'Ticker']")

    df["realized_parkinson"] = parkinson_volatility(df["High"], df["Low"])
    pieces = []
    for ticker, group in df.groupby(level="Ticker", sort=False):
        g = group.droplevel("Ticker").copy()
        g["target_parkinson_next"] = g["realized_parkinson"].shift(-1)
        g["target_log_return_next"] = np.log(g["Adj Close"].shift(-1) / g["Adj Close"])
        g["target_abs_return_next"] = g["target_log_return_next"].abs()
        g["Ticker"] = ticker
        pieces.append(g.reset_index().set_index(["Date", "Ticker"]))
    return pd.concat(pieces).sort_index()


def assert_target_alignment(panel_with_targets: pd.DataFrame, atol: float = 1e-12) -> None:
    df = panel_with_targets.sort_index()
    for ticker, group in df.groupby(level="Ticker"):
        g = group.droplevel("Ticker")
        expected_park = parkinson_volatility(g["High"], g["Low"]).shift(-1)
        expected_log = np.log(g["Adj Close"].shift(-1) / g["Adj Close"])
        expected_abs = expected_log.abs()
        if not np.allclose(
            g["target_parkinson_next"].dropna(),
            expected_park.dropna(),
            atol=atol,
            rtol=0,
        ):
            raise AssertionError(f"{ticker}: Parkinson target is not shifted by exactly one row")
        if not np.allclose(
            g["target_abs_return_next"].dropna(),
            expected_abs.dropna(),
            atol=atol,
            rtol=0,
        ):
            raise AssertionError(
                f"{ticker}: absolute-return target is not shifted by exactly one row"
            )
        if not np.allclose(
            g["target_log_return_next"].dropna(),
            expected_log.dropna(),
            atol=atol,
            rtol=0,
        ):
            raise AssertionError(f"{ticker}: log-return target is not shifted by exactly one row")
