from __future__ import annotations

import numpy as np
import pandas as pd


def _max_drawdown(returns: pd.Series) -> float:
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def volatility_targeting_metrics(
    df: pd.DataFrame,
    prediction_cols: list[str],
    return_col: str = "target_log_return_next",
    target_annual_vol: float = 0.10,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    rows = []
    daily_target = target_annual_vol / np.sqrt(252)
    realized_return = np.expm1(df[return_col])

    for col in prediction_cols:
        pred_vol = df[col].replace(0, np.nan).abs()
        exposure = (daily_target / pred_vol).clip(upper=max_leverage).fillna(0.0)
        strategy_returns = exposure * realized_return
        rows.append(
            {
                "scaler": col,
                "annualized_return": float(strategy_returns.mean() * 252),
                "realized_volatility": float(strategy_returns.std(ddof=0) * np.sqrt(252)),
                "max_drawdown": _max_drawdown(strategy_returns),
                "mean_exposure": float(exposure.mean()),
                "turnover": float(exposure.diff().abs().fillna(0.0).mean()),
                "observations": int(strategy_returns.notna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("scaler").sort_values("realized_volatility")
