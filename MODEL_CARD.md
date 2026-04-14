# Model Card — mlp

## Overview
- Task: next-day realized-volatility forecasting (Garman-Klass variance) for 14
  US equity/sector ETFs, 2015-2025.
- Selected model: **mlp** (best out-of-sample QLIKE under expanding
  walk-forward evaluation).
- Prediction space: log-variance with a safe exponential inverse (strictly
  positive), bounded to a generous multiple of the observed training range.

## Out-of-sample performance (from reports/tables/metrics_overall.csv)
- QLIKE (primary): 0.310439
- RMSE: 0.033296   MAE: 0.001036   Spearman: 0.6923
- Evaluated rows: 21,098

## Intended use & scope
- Research/educational forecast-accuracy study. **Not** investment advice and
  not a trading strategy; no transaction costs, borrow, or market impact modeled.

## Training data & protocol
- Adjusted daily OHLCV (provider-agnostic; yfinance fallback, cached under
  data/raw). Expanding-window walk-forward, quarterly refit, out-of-sample from
  2020. Scalers/selection fit on each fold's training slice only.

## Limitations
- Daily data cannot observe intraday path beyond the high-low range.
- Small, liquid ETF universe; do not generalize to single names without retest.
- yfinance data can be revised; replace with institutional data for production.

## Provenance
- code_sha256: `2662489ed98790abfa1e78cb85000a8261f53a48dbfe6e0957e1b4a8008e7b36`
- dataset_sha256: `e56721b9e303f9aa13415b2932a314e81fe97f098a1bbccf321723347b58b55a`
