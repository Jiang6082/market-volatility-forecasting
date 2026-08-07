# Volatility-Targeting Study (educational)

> **This is not a trading strategy and not investment advice.** It is a
> deliberately simple, clearly-separated economic reading of the variance
> forecasts. It is long-only, equal-weighted across the ETF universe, and
> ignores borrow, shorting, slippage, and market impact. Only a linear
> transaction cost of **1.0 bps** on daily
> turnover is modelled. Statistical forecast accuracy (QLIKE etc.) lives in
> `RESULTS.md`; this file is separate on purpose.

## Rule

At date `t`, scale next-day exposure to a constant target volatility of
**10%** annualized:
`w_t = clip(target_daily_vol / sqrt(forecast_var_t), 0, 2.0)`.
The position earns `w_t * r_(t+1)` minus transaction costs on `|w_t - w_(t-1)|`.

## Net-of-cost results (ranked by net Sharpe)

|              |   ann_return_net |   ann_vol |   sharpe_gross |   sharpe_net |   max_drawdown |   avg_leverage |
|:-------------|-----------------:|----------:|---------------:|-------------:|---------------:|---------------:|
| mlp          |           0.0785 |    0.1115 |         0.7344 |       0.7041 |        -0.1596 |         0.8102 |
| gbrt         |           0.0778 |    0.1166 |         0.6891 |       0.667  |        -0.1791 |         0.8275 |
| garch        |           0.0534 |    0.0828 |         0.6563 |       0.6443 |        -0.1135 |         0.5855 |
| ensemble     |           0.0712 |    0.1117 |         0.6602 |       0.6377 |        -0.1683 |         0.8181 |
| egarch       |           0.0513 |    0.083  |         0.6306 |       0.6181 |        -0.1272 |         0.5729 |
| har_ols      |           0.0682 |    0.1171 |         0.6022 |       0.5825 |        -0.1743 |         0.8303 |
| ridge        |           0.0617 |    0.111  |         0.5768 |       0.5557 |        -0.1678 |         0.8246 |
| persistence  |           0.0632 |    0.1156 |         0.607  |       0.5465 |        -0.1818 |         0.8487 |
| buy_and_hold |           0.1081 |    0.2035 |         0.5313 |       0.5312 |        -0.3877 |         1      |
| rolling_mean |           0.055  |    0.1046 |         0.5299 |       0.5261 |        -0.177  |         0.7145 |

## Reading

- Best net Sharpe: **mlp**. Buy-and-hold net Sharpe: **0.531**.
- Vol-targeting aims to *stabilize* realized volatility near the target and can
  improve risk-adjusted return, but any edge here is modest and cost-sensitive;
  it should not be read as a deployable strategy.
