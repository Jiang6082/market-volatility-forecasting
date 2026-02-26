"""Download (or reuse cached) adjusted daily OHLCV data into data/raw.

Stage 1 of the pipeline. Thin wrapper over the ``download`` subcommand.

    python scripts/download_data.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.train import main


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--force-download", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    argv = ["download", "--config", args.config]
    if args.force_download:
        argv.append("--force-download")
    main(argv)
