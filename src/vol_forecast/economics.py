"""Educational volatility-targeting study (Phase 13).

CLEARLY SEPARATED FROM STATISTICAL ACCURACY. This translates a variance forecast
into a simple risk-scaling rule and reports net-of-cost risk/return statistics,
purely to give an economic reading of the forecasts. It is **not** a trading
strategy and **not** investment advice: it is long-only, uses equal-weighted
ETFs, and ignores borrow, shorting, slippage, and market impact. Only a linear
transaction cost on turnover is modelled.

Rule: at date t, scale next-day exposure to a constant target volatility,
``w_t = clip(target_daily_vol / sqrt(forecast_var_t), 0, leverage_cap)``. The
position earns ``w_t * r_{t+1}`` minus ``cost_bps * |w_t - w_{t-1}|``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_FLOOR = 1e-12


def _drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0)) if len(equity) else float("nan")


def _strategy_stats(daily_net: pd.Series, gross: pd.Series, leverage: pd.Series, ann: int) -> dict:
    equity = (1.0 + daily_net).cumprod().to_numpy()
    vol = daily_net.std()
    gross_vol = gross.std()
    return {
        "ann_return_net": float(daily_net.mean() * ann),
        "ann_vol": float(vol * np.sqrt(ann)),
        "sharpe_gross": float(gross.mean() / gross_vol * np.sqrt(ann)) if gross_vol > 0 else np.nan,
        "sharpe_net": float(daily_net.mean() / vol * np.sqrt(ann)) if vol > 0 else np.nan,
        "max_drawdown": _drawdown(equity),
        "avg_leverage": float(leverage.mean()),
    }


def volatility_targeting(
    predictions: pd.DataFrame,
    returns: pd.Series,
    models: list[str],
    target_annual_vol: float = 0.10,
    cost_bps: float = 1.0,
    leverage_cap: float = 2.0,
    ann: int = 252,
    floor: float = _FLOOR,
) -> pd.DataFrame:
    """Net-of-cost risk/return stats per model plus an equal-weight buy-and-hold.

    ``returns`` is the realized next-day log return aligned to the prediction
    index (row t holds the return realized on t+1).
    """
    target_daily = target_annual_vol / np.sqrt(ann)
    ret = returns.reindex(predictions.index)
    rows: dict[str, dict] = {}

    def _portfolio(weight_col: pd.Series) -> dict:
        df = pd.DataFrame({"w": weight_col, "r": ret}).dropna()
        df = df.sort_index()
        gross_parts, net_parts, lev_parts = [], [], []
        for _, g in df.groupby(level="Ticker", sort=False):
            gg = g.droplevel("Ticker").sort_index()
            w = gg["w"]
            turnover = w.diff().abs().fillna(w.abs())
            gross_r = w * gg["r"]
            net_r = gross_r - (cost_bps / 1e4) * turnover
            gross_parts.append(gross_r)
            net_parts.append(net_r)
            lev_parts.append(w)
        gross = pd.concat(gross_parts).groupby(level=0).mean()
        net = pd.concat(net_parts).groupby(level=0).mean()
        lev = pd.concat(lev_parts).groupby(level=0).mean()
        return _strategy_stats(net.sort_index(), gross.sort_index(), lev, ann)

    for m in models:
        vol_fc = np.sqrt(np.clip(predictions[m].to_numpy(float), floor, None))
        w = np.clip(target_daily / vol_fc, 0.0, leverage_cap)
        rows[m] = _portfolio(pd.Series(w, index=predictions.index))

    # Equal-weight, always-invested benchmark (w = 1).
    rows["buy_and_hold"] = _portfolio(pd.Series(1.0, index=predictions.index))

    out = pd.DataFrame(rows).T
    return out.sort_values("sharpe_net", ascending=False)


def run_volatility_study(config: dict) -> pd.DataFrame:
    """Load saved predictions + realized returns, run the study, write artifacts."""
    from pathlib import Path

    from vol_forecast.backtest import model_columns
    from vol_forecast.dataset import load_or_build_panel
    from vol_forecast.targets import add_targets

    reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
    preds = pd.read_parquet(reports_dir / "predictions.parquet")
    preds["Date"] = pd.to_datetime(preds["Date"])
    preds = preds.set_index(["Date", "Ticker"])
    models = model_columns(preds)

    panel = load_or_build_panel(config)
    returns = add_targets(panel)["target_log_return_next"]

    econ = config.get("economics", {})
    table = volatility_targeting(
        preds,
        returns,
        models,
        target_annual_vol=float(econ.get("target_annual_vol", 0.10)),
        cost_bps=float(econ.get("transaction_cost_bps", 1.0)),
        leverage_cap=float(econ.get("leverage_cap", 2.0)),
        ann=int(econ.get("trading_days", 252)),
    )

    tables_dir = reports_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / "volatility_targeting.csv")
    try:
        (tables_dir / "volatility_targeting.tex").write_text(
            table.round(4).to_latex(), encoding="utf-8"
        )
    except Exception:  # pragma: no cover
        pass
    Path("ECONOMICS.md").write_text(_economics_markdown(table, config), encoding="utf-8")
    return table


def _economics_markdown(table: pd.DataFrame, config: dict) -> str:
    econ = config.get("economics", {})
    best = table.index[0]
    bh_sharpe = table.loc["buy_and_hold", "sharpe_net"] if "buy_and_hold" in table.index else np.nan
    return f"""# Volatility-Targeting Study (educational)

> **This is not a trading strategy and not investment advice.** It is a
> deliberately simple, clearly-separated economic reading of the variance
> forecasts. It is long-only, equal-weighted across the ETF universe, and
> ignores borrow, shorting, slippage, and market impact. Only a linear
> transaction cost of **{econ.get("transaction_cost_bps", 1.0)} bps** on daily
> turnover is modelled. Statistical forecast accuracy (QLIKE etc.) lives in
> `RESULTS.md`; this file is separate on purpose.

## Rule

At date `t`, scale next-day exposure to a constant target volatility of
**{econ.get("target_annual_vol", 0.10):.0%}** annualized:
`w_t = clip(target_daily_vol / sqrt(forecast_var_t), 0, {econ.get("leverage_cap", 2.0)})`.
The position earns `w_t * r_(t+1)` minus transaction costs on `|w_t - w_(t-1)|`.

## Net-of-cost results (ranked by net Sharpe)

{table.round(4).to_markdown()}

## Reading

- Best net Sharpe: **{best}**. Buy-and-hold net Sharpe: **{bh_sharpe:.3f}**.
- Vol-targeting aims to *stabilize* realized volatility near the target and can
  improve risk-adjusted return, but any edge here is modest and cost-sensitive;
  it should not be read as a deployable strategy.
"""
