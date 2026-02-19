from __future__ import annotations

import pandas as pd


def add_baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_index()
    pieces = []
    for ticker, group in out.groupby(level="Ticker", sort=False):
        g = group.droplevel("Ticker").copy()
        rv = g["realized_parkinson"]
        g["baseline_prev_day_parkinson"] = rv
        g["baseline_roll5_parkinson"] = rv.rolling(5, min_periods=5).mean()
        g["baseline_roll20_parkinson"] = rv.rolling(20, min_periods=20).mean()
        g["Ticker"] = ticker
        pieces.append(g.reset_index().set_index(["Date", "Ticker"]))
    return pd.concat(pieces).sort_index()


BASELINE_COLUMNS = [
    "baseline_prev_day_parkinson",
    "baseline_roll5_parkinson",
    "baseline_roll20_parkinson",
]
