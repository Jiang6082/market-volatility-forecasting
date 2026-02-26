import numpy as np
import pandas as pd

from vol_forecast.experiment import volatility_targeting_metrics


def test_volatility_targeting_metrics_are_finite():
    df = pd.DataFrame(
        {
            "target_log_return_next": np.linspace(-0.01, 0.01, 20),
            "model_pred": np.full(20, 0.012),
            "baseline_pred": np.full(20, 0.015),
        }
    )
    out = volatility_targeting_metrics(df, ["model_pred", "baseline_pred"])
    assert set(out.index) == {"model_pred", "baseline_pred"}
    assert np.isfinite(out["realized_volatility"]).all()
    assert (out["observations"] == 20).all()
