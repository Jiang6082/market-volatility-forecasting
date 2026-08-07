# Data Provenance & Lineage

## Source

- Primary provider: **yfinance** (adjusted daily OHLCV), cached under
  `data/raw/*.csv`. Alpaca is supported by the data layer and preferred when
  `ALPACA_API_KEY`/`ALPACA_SECRET_KEY` are set, but a live Alpaca pull requires
  your own credentials and is not performed in this repo.
- Requested range: 2015-01-01 to 2025-12-31.
- Price policy: raw OHLC for range-based estimators (Garman-Klass, Parkinson);
  adjusted close for return-style features and the squared-return target.

## Manifest

`data/processed/manifest.json` records the provider, retrieval timestamp, per-file
SHA-256 hashes, row counts, and coverage. Rows: **38531**,
covering **2015-01-02** to **2025-12-31**.

## Validation

Two checks on a sample of tickers (comparing daily log returns, which are robust
to adjustment differences):

1. **Reproducibility** — re-fetch from the source (yfinance) and confirm the
   cache matches. Minimum return correlation across the sample: **1.0000**.
2. **Independent cross-source (Stooq)** — best effort; Stooq now gates automated
   requests, so this may report "unavailable" from CI/sandbox environments.

|     |   cached_rows |   yfinance_refetch_corr |   yfinance_refetch_maxdiff | yfinance_refetch_status   |   stooq_corr |   stooq_maxdiff | stooq_status             |
|:----|--------------:|------------------------:|---------------------------:|:--------------------------|-------------:|----------------:|:-------------------------|
| SPY |          2766 |                       1 |                1.23097e-06 | ok                        |          nan |             nan | unavailable (ValueError) |
| QQQ |          2766 |                       1 |                1.23611e-06 | ok                        |          nan |             nan | unavailable (ValueError) |
| IWM |          2766 |                       1 |                1.22124e-06 | ok                        |          nan |             nan | unavailable (ValueError) |
| DIA |          2766 |                       1 |                2.21886e-06 | ok                        |          nan |             nan | unavailable (ValueError) |

## Reproduce

```bash
python scripts/verify_data.py --config configs/default.yaml
```
