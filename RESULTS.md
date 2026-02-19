# Results

## Dataset

- ETF universe: SPY, QQQ, IWM, XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY
- Date request: 2015-01-01 through 2025-12-31
- Panel policy: per-ETF available histories are allowed; XLC and XLRE therefore enter when data exists instead of forcing a balanced panel.
- Price policy: raw OHLC is used for Parkinson high-low volatility; adjusted close is used for return-style features and the secondary absolute-return target.
- ETF-day observations after feature and target cleaning: **36,804**
- Target: `target_parkinson_next`, next-day Parkinson realized volatility.

### Coverage

| ticker   | start               | end                 |   rows |   expected_business_days |   coverage_pct |   missing_values |
|:---------|:--------------------|:--------------------|-------:|-------------------------:|---------------:|-----------------:|
| IWM      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| QQQ      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| SPY      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLB      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLC      | 2018-06-19 00:00:00 | 2025-12-31 00:00:00 |   1895 |                     1967 |         0.9634 |                0 |
| XLE      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLF      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLI      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLK      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLP      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLRE     | 2015-10-08 00:00:00 | 2025-12-31 00:00:00 |   2573 |                     2670 |         0.9637 |                0 |
| XLU      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLV      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |
| XLY      | 2015-01-02 00:00:00 | 2025-12-31 00:00:00 |   2766 |                     2869 |         0.9641 |                0 |

## Model Metrics

### Validation

| model                       |      MAE |     RMSE |        R2 |   Spearman |    N |
|:----------------------------|---------:|---------:|----------:|-----------:|-----:|
| mlp                         | 0.002986 | 0.004117 |  0.375535 |   0.647003 | 7014 |
| random_forest               | 0.002992 | 0.004188 |  0.353824 |   0.65261  | 7014 |
| hist_gradient_boosting      | 0.003004 | 0.00424  |  0.337914 |   0.642397 | 7014 |
| ridge                       | 0.003051 | 0.004191 |  0.352845 |   0.634507 | 7014 |
| linear_regression           | 0.003051 | 0.004192 |  0.352756 |   0.634478 | 7014 |
| baseline_roll5_parkinson    | 0.003109 | 0.00426  |  0.331527 |   0.631011 | 7014 |
| baseline_roll20_parkinson   | 0.003203 | 0.004365 |  0.298011 |   0.593859 | 7014 |
| baseline_prev_day_parkinson | 0.003796 | 0.005234 | -0.009272 |   0.523092 | 7014 |

### Held-Out Test

| model                       |      MAE |     RMSE |       R2 |   Spearman |    N |
|:----------------------------|---------:|---------:|---------:|-----------:|-----:|
| random_forest               | 0.002432 | 0.003662 | 0.487427 |   0.541483 | 7014 |
| hist_gradient_boosting      | 0.002437 | 0.003724 | 0.469849 |   0.535349 | 7014 |
| ridge                       | 0.002537 | 0.003855 | 0.432001 |   0.511964 | 7014 |
| linear_regression           | 0.002537 | 0.003855 | 0.43194  |   0.511886 | 7014 |
| mlp                         | 0.002562 | 0.003856 | 0.431561 |   0.525139 | 7014 |
| baseline_roll5_parkinson    | 0.00269  | 0.004433 | 0.248904 |   0.498211 | 7014 |
| baseline_roll20_parkinson   | 0.002852 | 0.004767 | 0.131472 |   0.458537 | 7014 |
| baseline_prev_day_parkinson | 0.003053 | 0.004544 | 0.210626 |   0.423723 | 7014 |

Primary baseline: `baseline_roll20_parkinson`.

Winning model on held-out MAE: **random_forest**.

MAE improvement over the 20-day baseline: **14.74%**.

Gradient-boosted trees beat the 20-day baseline: **True**.

PyTorch MLP status: **yes, lower test MAE than 20-day baseline**.

## ETF-Level Test Performance

| Ticker   |      MAE |     RMSE |       R2 |   Spearman |   N |
|:---------|---------:|---------:|---------:|-----------:|----:|
| XLP      | 0.001767 | 0.002384 | 0.389164 |   0.322556 | 501 |
| XLV      | 0.002095 | 0.002919 | 0.442355 |   0.426789 | 501 |
| SPY      | 0.002102 | 0.003251 | 0.585449 |   0.603238 | 501 |
| XLI      | 0.002169 | 0.00315  | 0.538226 |   0.447515 | 501 |
| XLC      | 0.002229 | 0.003356 | 0.494007 |   0.437779 | 501 |
| XLF      | 0.002232 | 0.003265 | 0.52638  |   0.416809 | 501 |
| XLB      | 0.002241 | 0.00326  | 0.486911 |   0.345791 | 501 |
| XLU      | 0.002281 | 0.003223 | 0.278872 |   0.215518 | 501 |
| XLRE     | 0.002323 | 0.003392 | 0.415162 |   0.413407 | 501 |
| QQQ      | 0.002662 | 0.004078 | 0.514975 |   0.548985 | 501 |
| XLY      | 0.002699 | 0.004151 | 0.457069 |   0.496647 | 501 |
| XLE      | 0.002929 | 0.00438  | 0.350824 |   0.228836 | 501 |
| IWM      | 0.003041 | 0.004585 | 0.367414 |   0.40958  | 501 |
| XLK      | 0.003275 | 0.004953 | 0.455939 |   0.472115 | 501 |

## Volatility-Regime Test Performance

| regime   |      MAE |     RMSE |        R2 |   Spearman |    N |
|:---------|---------:|---------:|----------:|-----------:|-----:|
| low_vol  | 0.002102 | 0.002481 | -7.56012  |    0.32248 | 2315 |
| mid_vol  | 0.001452 | 0.001963 | -5.90987  |    0.14677 | 2384 |
| high_vol | 0.00377  | 0.005523 |  0.279349 |    0.32918 | 2315 |

## Walk-Forward Evaluation

Mean metrics across chronological walk-forward folds.

| model                       |      MAE |     RMSE |        R2 |   Spearman |      N |
|:----------------------------|---------:|---------:|----------:|-----------:|-------:|
| random_forest               | 0.002655 | 0.003817 |  0.33417  |   0.567305 | 3343.2 |
| hist_gradient_boosting      | 0.002691 | 0.003933 |  0.30179  |   0.554252 | 3343.2 |
| ridge                       | 0.002718 | 0.003859 |  0.317061 |   0.546006 | 3343.2 |
| linear_regression           | 0.002718 | 0.003859 |  0.316964 |   0.545954 | 3343.2 |
| baseline_roll5_parkinson    | 0.002843 | 0.004158 |  0.239175 |   0.527815 | 3343.2 |
| baseline_roll20_parkinson   | 0.002975 | 0.00435  |  0.180028 |   0.483449 | 3343.2 |
| baseline_prev_day_parkinson | 0.003307 | 0.004667 | -0.021582 |   0.444842 | 3343.2 |

## Feature Ablation

Best model retrained after removing each feature group. Positive `delta_vs_full_model_MAE` means the removed group helped the full model.

| feature_group_removed   |   features_removed |      MAE |   delta_vs_full_model_MAE |
|:------------------------|-------------------:|---------:|--------------------------:|
| returns                 |                 17 | 0.002503 |                   7.1e-05 |
| recent_volatility       |                 19 | 0.002449 |                   1.7e-05 |
| cross_asset_market      |                  3 | 0.002444 |                   1.2e-05 |
| volume                  |                  9 | 0.002435 |                   3e-06   |
| market_regime           |                  1 | 0.002432 |                   0       |

Strongest feature group by ablation: **returns**.

## Educational Volatility-Targeting Experiment

Predicted volatility is used to scale next-day exposure with conservative leverage caps. This is not presented as an investable trading strategy.

| scaler                    |   annualized_return |   realized_volatility |   max_drawdown |   mean_exposure |   turnover |   observations |
|:--------------------------|--------------------:|----------------------:|---------------:|----------------:|-----------:|---------------:|
| random_forest             |            0.165771 |              0.137681 |      -0.144653 |         1.1301  |   0.156328 |            501 |
| baseline_roll20_parkinson |            0.189078 |              0.150071 |      -0.15804  |         1.12497 |   0.030619 |            501 |

## Limitations

- Daily OHLCV data cannot observe intraday path dynamics beyond the high-low range.
- ETF universe is liquid but small; conclusions should not be generalized to individual equities without retesting.
- yfinance data can be revised and should be replaced by institutional data for production research.
- The volatility-targeting experiment, if run, is educational and excludes transaction-cost, borrow, and market-impact modeling.

## Resume-Support Checklist

1. Gradient-boosted trees beat the 20-day baseline: **True**.
2. Verified percentage improvement in MAE: **14.74%**.
3. Strongest feature group: **returns**.
4. Exact ETF-day observations: **36,804**.
5. PyTorch MLP added value: **yes, lower test MAE than 20-day baseline**.
6. Three-bullet resume description:
   - Built a reproducible Python ML pipeline forecasting next-day Parkinson volatility for 14 liquid U.S. equity and sector ETFs.
   - Evaluated chronological train/validation/test splits with MAE, RMSE, R2, Spearman correlation, ETF slices, volatility-regime slices, and feature ablations.
   - Achieved a verified **14.74%** test MAE change versus the 20-day rolling volatility baseline using **random_forest**.
7. Resume claims to remove or revise:
   - Do not claim trading profitability unless the optional volatility-targeting experiment is run and documented.
   - Do not claim intraday modeling; the target uses daily high-low information only.
   - Do not claim deep learning superiority unless `mlp` beats the selected baseline in the generated metrics.
