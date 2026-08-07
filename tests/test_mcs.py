"""Phase 16: Model Confidence Set."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.mcs import model_confidence_set


def test_mcs_excludes_clearly_worse_models():
    rng = np.random.default_rng(0)
    n = 500
    common = rng.normal(0, 0.3, size=n)  # shared shock -> correlated losses
    losses = pd.DataFrame(
        {
            "good": 1.00 + common + rng.normal(0, 0.1, n),
            "close": 1.02 + common + rng.normal(0, 0.1, n),
            "bad": 1.60 + common + rng.normal(0, 0.1, n),
            "worse": 2.20 + common + rng.normal(0, 0.1, n),
        }
    )
    res = model_confidence_set(losses, alpha=0.10, n_boot=400, seed=1)
    assert res.loc["good", "in_mcs"]  # best model retained
    assert not res.loc["worse", "in_mcs"]  # clearly worst excluded
    assert not res.loc["bad", "in_mcs"]
    # best model has lowest average loss
    assert res["avg_loss"].idxmin() == "good"


def test_mcs_keeps_all_when_models_are_equivalent():
    rng = np.random.default_rng(0)
    n = 400
    common = rng.normal(0, 0.5, size=n)
    losses = pd.DataFrame({m: 1.0 + common + rng.normal(0, 0.05, n) for m in ["a", "b", "c"]})
    res = model_confidence_set(losses, alpha=0.10, n_boot=400, seed=2)
    assert res["in_mcs"].all()


def test_mcs_p_values_are_probabilities():
    rng = np.random.default_rng(3)
    losses = pd.DataFrame({m: rng.normal(1.0, 0.3, 300) for m in ["a", "b", "c", "d"]})
    res = model_confidence_set(losses, alpha=0.10, n_boot=300, seed=3)
    assert (res["mcs_p_value"] >= 0).all() and (res["mcs_p_value"] <= 1).all()
    assert res["in_mcs"].any()  # at least one model is always in the MCS
