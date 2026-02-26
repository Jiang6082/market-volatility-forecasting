"""Build the leakage-safe model dataset (targets + features) into data/processed.

Stage 2 of the pipeline. Thin wrapper over the ``features`` subcommand.

    python scripts/build_dataset.py --config configs/default.yaml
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
    argv = ["features", "--config", args.config]
    if args.use_processed:
        argv.append("--use-processed")
    main(argv)
