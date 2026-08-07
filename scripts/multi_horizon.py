"""Multi-horizon walk-forward sweep (Phase 12).

Runs the expanding walk-forward for 5- and 21-day average-variance targets and
writes reports/tables/qlike_by_horizon.csv. Uses a lighter model set by default
(no MLP) to keep runtime reasonable.

    python scripts/multi_horizon.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.multihorizon import run_multi_horizon


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--horizons", default="5,21", help="comma-separated horizons in trading days")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    horizons = tuple(int(h) for h in args.horizons.split(","))
    table = run_multi_horizon(load_config(args.config), horizons=horizons)
    tables_dir = Path("reports/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / "qlike_by_horizon.csv")
    print("QLIKE by horizon (mean daily variance over next h days):")
    print(table.round(6).to_string())
