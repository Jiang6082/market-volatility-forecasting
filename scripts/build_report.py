"""Build the evaluation report from saved predictions (Phase 8).

Consumes reports/predictions.parquet (written by the backtest) and produces the
metric tables (CSV + LaTeX), diagnostic figures (PNG), permutation importance,
and a regenerated RESULTS.md. Does not retrain models.

    python scripts/build_report.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.reporting import run_evaluation


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    results = run_evaluation(load_config(args.config))
    print("Best model (QLIKE):", results["best_model"])
    print(results["overall"].round(6).to_string())
