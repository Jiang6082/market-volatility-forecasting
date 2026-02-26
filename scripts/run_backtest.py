"""Run the walk-forward backtest for all models and write report artifacts.

Stage 3 of the pipeline. Thin wrapper over the ``train`` subcommand: trains
every model, evaluates them, writes the report CSVs/figures, and refreshes
RESULTS.md.

    python scripts/run_backtest.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.train import main


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--use-processed",
        action="store_true",
        help="Reuse an existing processed panel instead of rebuilding from raw.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    argv = ["train", "--config", args.config]
    if args.use_processed:
        argv.append("--use-processed")
    main(argv)
