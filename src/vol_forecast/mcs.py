"""Model Confidence Set (Hansen, Lunde & Nason 2011).

Given per-period losses for a collection of models, the MCS is the subset that
contains the best model(s) with a given confidence, correcting for the
multiple comparisons that pairwise Diebold-Mariano tests ignore.

This implements the ``T_max`` (studentised deviation) elimination test with a
moving-block bootstrap over the time index (to respect serial dependence).
Losses are aggregated to one value per date per model before the test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vol_forecast.metrics import qlike_series


def losses_by_date(
    predictions: pd.DataFrame, models: list[str], floor: float = 1e-12
) -> pd.DataFrame:
    """Per-date mean QLIKE loss for each model (index = date, columns = models)."""
    out = {}
    for m in models:
        s = pd.Series(
            qlike_series(predictions["y_true"], predictions[m], floor), index=predictions.index
        )
        out[m] = s.groupby(level="Date").mean()
    return pd.DataFrame(out).sort_index()


def _moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])
    return idx[:n]


def model_confidence_set(
    losses: pd.DataFrame,
    alpha: float = 0.10,
    n_boot: int = 1000,
    block: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute the (1 - alpha) Model Confidence Set via T_max elimination.

    Returns a DataFrame indexed by model with columns:
    ``mcs_p_value`` (monotone elimination p-value), ``in_mcs`` (p >= alpha),
    ``avg_loss``, and ``eliminated_order`` (0 = survived to the end).
    """
    models = list(losses.columns)
    L = losses.to_numpy(dtype=float)
    n = L.shape[0]
    rng = np.random.default_rng(seed)
    if block is None:
        block = max(1, min(n, int(round(n ** (1 / 3)))))
    boot_idx = [_moving_block_indices(n, block, rng) for _ in range(n_boot)]

    surviving = list(range(len(models)))
    mcs_p: dict[int, float] = {}
    order: dict[int, int] = {}
    running_p = 0.0
    step = 0

    while len(surviving) > 1:
        sub = L[:, surviving]  # (n, k)
        dbar = sub.mean(axis=0)
        rel = dbar - dbar.mean()  # relative loss vs set mean
        boot_rel = np.empty((n_boot, len(surviving)))
        for bi, idx in enumerate(boot_idx):
            bs = sub[idx, :].mean(axis=0)
            boot_rel[bi] = bs - bs.mean()
        var_rel = boot_rel.var(axis=0) + 1e-18
        t = rel / np.sqrt(var_rel)
        t_max = float(t.max())
        boot_tmax = ((boot_rel - rel) / np.sqrt(var_rel)).max(axis=1)
        p = float(np.mean(boot_tmax >= t_max))
        running_p = max(running_p, p)  # MCS p-values are monotone non-decreasing

        worst_local = int(np.argmax(t))
        worst_global = surviving[worst_local]
        mcs_p[worst_global] = running_p
        order[worst_global] = step + 1
        step += 1
        if p >= alpha:
            break
        surviving.pop(worst_local)

    for g in surviving:
        mcs_p.setdefault(g, max(running_p, 1.0))
        order.setdefault(g, 0)

    avg_loss = L.mean(axis=0)
    rows = {
        models[g]: {
            "mcs_p_value": mcs_p[g],
            "in_mcs": bool(mcs_p[g] >= alpha),
            "avg_loss": float(avg_loss[g]),
            "eliminated_order": order[g],
        }
        for g in range(len(models))
    }
    return pd.DataFrame(rows).T.sort_values("avg_loss")
