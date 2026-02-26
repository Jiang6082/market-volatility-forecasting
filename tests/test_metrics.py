import numpy as np

from vol_forecast.evaluate import regression_metrics


def test_regression_metrics_perfect_prediction():
    y = np.array([0.1, 0.2, 0.3, 0.4])
    metrics = regression_metrics(y, y)
    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert metrics["R2"] == 1
    assert metrics["Spearman"] == 1
    assert metrics["N"] == 4
