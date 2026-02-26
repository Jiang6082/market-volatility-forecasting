# Market Volatility Forecasting

End-to-end quantitative ML pipeline for forecasting next-day realized volatility across 14 liquid U.S. equity and sector ETFs using daily OHLCV data.

The primary target is next-day Parkinson realized volatility. It uses daily high-low information, stays compatible with daily data, and is a defensible target for a quantitative-research interview.

## Research Design

```mermaid
flowchart LR
    A["Raw or cached OHLCV"] --> B["Validated Date/Ticker panel"]
    B --> C["Next-day volatility targets"]
    C --> D["Leakage-safe features through day t"]
    D --> E["Chronological validation"]
    E --> F["Baselines and ML models"]
    F --> G["Metrics, ablations, regimes, plots"]
    G --> H["Resume-safe RESULTS.md"]
```

## ETF Universe

`SPY`, `QQQ`, `IWM`, `XLB`, `XLC`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLRE`, `XLU`, `XLV`, `XLY`

The default configuration allows per-ETF available histories. This preserves older observations for ETFs with longer histories while still including newer funds such as XLC and XLRE when available. Coverage is reported in `reports/coverage.csv` and generated `RESULTS.md`.

## Price Policy

- Raw `Open`, `High`, `Low`, and `Close` are used for high-low and intraday range features.
- `Adj Close` is used for return-style features and the secondary absolute-return target.
- Fresh yfinance downloads use `auto_adjust=False` so raw OHLC and adjusted close remain distinct.

This policy avoids mixing adjusted and unadjusted fields silently.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[data,dev]"
pytest
python -m vol_forecast.train sample-data
python -m vol_forecast.train train --config configs/default.yaml
```

`sample-data` creates a deterministic synthetic panel for quick smoke tests. The full `train` command downloads or reuses cached ETF CSVs, builds features, trains models, writes report CSVs, creates plots, saves model artifacts, and refreshes `RESULTS.md`.

PyTorch is only required to train the MLP; install it when needed with `pip install -e ".[torch]"`.

## CLI Commands

Staged pipeline (each script is a thin wrapper over the `vol_forecast.train` subcommands):

```bash
python scripts/download_data.py --config configs/default.yaml   # 1. raw OHLCV -> data/raw
python scripts/build_dataset.py --config configs/default.yaml   # 2. targets + features -> data/processed
python scripts/run_backtest.py  --config configs/default.yaml   # 3. train + evaluate all models
python scripts/build_report.py                                  # 4. build reports/dashboard.html
```

Equivalent module entry point:

```bash
python -m vol_forecast.train sample-data
python -m vol_forecast.train download --config configs/default.yaml
python -m vol_forecast.train features --config configs/default.yaml --use-processed
python -m vol_forecast.train train --config configs/default.yaml
```

## Repository Layout

```text
market-volatility-forecasting/
|-- README.md
|-- RESULTS.md
|-- requirements.txt
|-- pyproject.toml
|-- configs/
|   `-- default.yaml
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- scripts/
|   |-- download_data.py
|   |-- build_dataset.py
|   |-- run_backtest.py
|   `-- build_report.py
|-- src/
|   `-- vol_forecast/
|       |-- data.py
|       |-- targets.py
|       |-- features.py
|       |-- splits.py
|       |-- baselines.py
|       |-- models.py
|       |-- train.py
|       |-- evaluate.py
|       |-- experiment.py
|       `-- plots.py
`-- tests/
```

## Target Definitions

For ETF `i` on date `t`, features use information available through the close of `t`. Targets are shifted one trading row ahead within each ETF.

Primary target:

```text
sigma_Parkinson,i(t+1) = sqrt((ln(High_i(t+1) / Low_i(t+1))^2) / (4 ln 2))
```

Secondary target:

```text
abs_return_i(t+1) = abs(ln(AdjClose_i(t+1) / AdjClose_i(t)))
```

The primary target is preferred for the resume narrative because the Parkinson estimator uses intraday high-low range information without requiring intraday bars.

## Feature Definitions

All rolling features are computed independently by ETF unless marked as cross-asset or market features.

- Lagged adjusted log returns: `ln(AdjClose_i(t) / AdjClose_i(t-k))`
- Rolling return volatility and rolling mean returns over 5, 10, 20, and 60 days
- Downside volatility using negative adjusted daily returns
- EWMA volatility estimates over 20 and 60 day spans
- Raw high-low range: `ln(High_i(t) / Low_i(t))`
- Rolling high-low range averages
- Intraday return: `ln(Close_i(t) / Open_i(t))`
- Overnight return: `ln(Open_i(t) / Close_i(t-1))`
- Rolling volume z-score
- Rolling turnover proxy: `ln(mean_w(Close_i(s) * Volume_i(s)))`
- Volume change: `ln(Volume_i(t)) - ln(Volume_i(t-1))`
- Moving-average gaps using adjusted close
- 60-day rolling drawdown using raw close
- Volatility-of-volatility using trailing 5-day volatility
- Volatility term slopes: 5-day minus 20-day and 20-day minus 60-day volatility
- SPY market return and SPY rolling volatility joined by date
- Sector-relative return: `r_i,1(t) - r_SPY,1(t)`
- Cross-sectional daily return percentile rank
- Simple market-regime indicator from trailing SPY volatility

## Validation Protocol

The default chronological split is:

- Train: 2015-01-01 through 2021-12-31
- Validation: 2022-01-01 through 2023-12-31
- Test: 2024-01-01 through 2025-12-31

Random train-test splitting is intentionally not used. The pipeline also performs true walk-forward evaluation by training and scoring models across chronological folds.

## Models

Baselines:

- Previous-day Parkinson volatility
- 5-day rolling Parkinson volatility
- 20-day rolling Parkinson volatility, the primary resume baseline

ML models:

- Linear regression
- Ridge regression
- HistGradientBoostingRegressor without random internal early stopping
- Optional random forest
- Small PyTorch MLP with standardized features, validation early stopping, seeded training, checkpointing, and loss history

## Evaluation

The pipeline reports:

- MAE, RMSE, R2, and Spearman rank correlation
- Model performance by ETF
- Model performance by volatility regime
- Walk-forward fold metrics
- Feature-group ablation against the full best model
- Educational volatility-targeting experiment with capped leverage

Generated artifacts include:

- `reports/test_metrics.csv`
- `reports/validation_metrics.csv`
- `reports/walk_forward_metrics.csv`
- `reports/etf_metrics.csv`
- `reports/regime_metrics.csv`
- `reports/ablation.csv`
- `reports/volatility_targeting.csv`
- `reports/test_predictions.csv`
- `reports/figures/prediction_vs_actual.png`
- `reports/figures/model_comparison.png`
- `reports/figures/ablation.png`

## Visual Dashboard

After running training, build a self-contained HTML dashboard:

```bash
python scripts/build_dashboard.py
python -m http.server 8765 --directory reports
```

Then open `http://127.0.0.1:8765/dashboard.html`.

The dashboard explains the project visually with model comparison, ETF-level errors, regime analysis, walk-forward validation, feature ablation, volatility-targeting results, and interactive prediction charts by ticker.

## Testing And Quality

```bash
pytest
ruff check .
```

The tests verify target alignment, adjusted-close return policy, feature construction, chronological split ordering, leakage resistance, metric behavior, coverage reporting, sample-data generation, and volatility-targeting metrics.

## Resume Guidance

Run the full pipeline before making performance claims. Use only the generated `RESULTS.md` values in your resume. Do not claim gradient-boosted trees, the PyTorch MLP, or volatility targeting added value unless the generated metrics support it.
