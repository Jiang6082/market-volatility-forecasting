"""Cross-provider data validation + provenance doc (Phase 17).

Cross-checks cached yfinance returns against Stooq for a sample of tickers and
writes reports/tables/data_validation.csv and DATA.md. Requires network for the
Stooq fetch.

    python scripts/verify_data.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.provenance import run_provenance


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


if __name__ == "__main__":
    table = run_provenance(load_config(_parse().config))
    print("Data validation (cache reproducibility vs yfinance re-fetch; Stooq cross-check):")
    print(table.round(6).to_string())
