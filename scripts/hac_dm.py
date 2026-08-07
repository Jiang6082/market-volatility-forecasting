"""HAC-corrected Diebold-Mariano for multi-step horizons (Phase 14).

Runs the 5- and 21-day walk-forward and tests whether the best model's QLIKE is
significantly lower than the persistence and HAR benchmarks, using Newey-West
(horizon-1 lags) to account for the overlap in multi-step targets. Writes
reports/tables/dm_hac_by_horizon.csv.

    python scripts/hac_dm.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.multihorizon import run_hac_dm


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--horizons", default="5,21")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    horizons = tuple(int(h) for h in args.horizons.split(","))
    table = run_hac_dm(load_config(args.config), horizons=horizons)
    tables_dir = Path("reports/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / "dm_hac_by_horizon.csv", index=False)
    print("HAC-corrected Diebold-Mariano (best vs benchmarks) by horizon:")
    print(table.round(4).to_string(index=False))
