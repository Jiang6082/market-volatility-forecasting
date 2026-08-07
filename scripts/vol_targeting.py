"""Educational volatility-targeting study with transaction costs (Phase 13).

Consumes reports/predictions.parquet + realized returns and writes
reports/tables/volatility_targeting.csv and ECONOMICS.md. Clearly separated from
the statistical forecast-accuracy results in RESULTS.md.

    python scripts/vol_targeting.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.economics import run_volatility_study


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


if __name__ == "__main__":
    table = run_volatility_study(load_config(_parse().config))
    print("Volatility-targeting (net of costs), ranked by net Sharpe:")
    print(table.round(4).to_string())
