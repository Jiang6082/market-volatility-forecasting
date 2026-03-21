"""Command-line entry point: download, build-dataset, and walk-forward backtest.

    python -m vol_forecast.train download   --config configs/default.yaml
    python -m vol_forecast.train features   --config configs/default.yaml
    python -m vol_forecast.train backtest   --config configs/default.yaml  # (alias: train)

The backtest runs the expanding-window walk-forward over the enabled models and
writes per-row predictions plus a first benchmark table (consumed by the
evaluation phase).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from vol_forecast import backtest
from vol_forecast.data import (
    build_panel,
    build_sample_panel,
    coverage_report,
    load_config,
    load_processed_panel,
)
from vol_forecast.dataset import build_model_frame


def set_global_seeds(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _prepare_panel(args: argparse.Namespace, config: dict):
    if getattr(args, "sample_data", False):
        return build_sample_panel(config, periods=int(getattr(args, "sample_periods", 900)))
    processed = config["data"].get("processed_parquet") or config["data"].get("processed_panel")
    if args.use_processed and processed and Path(processed).exists():
        panel = load_processed_panel(processed)
        return panel, coverage_report(panel.reset_index())
    return build_panel(config, force_download=args.force_download)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", default="configs/default.yaml")
        sub.add_argument("--force-download", action="store_true")
        sub.add_argument("--use-processed", action="store_true")
        sub.add_argument("--sample-data", action="store_true")
        sub.add_argument("--sample-periods", type=int, default=900)

    for name in ("backtest", "train", "features", "download", "sample-data"):
        add_common(subparsers.add_parser(name))

    argv = list(sys.argv[1:]) if argv is None else list(argv)
    if not argv or argv[0].startswith("-"):
        argv = ["backtest", *argv]
    args = parser.parse_args(argv)
    if args.command == "sample-data":
        args.sample_data = True

    config = load_config(args.config)
    set_global_seeds(int(config.get("project", {}).get("random_seed", 42)))

    if args.command in {"download", "sample-data"}:
        _, coverage = _prepare_panel(args, config)
        reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
        reports_dir.mkdir(parents=True, exist_ok=True)
        coverage.to_csv(reports_dir / "coverage.csv", index=False)
        print(coverage.to_string(index=False))
        return

    if args.command == "features":
        model_df, features, target_col = build_model_frame(config, force=args.force_download)
        out = Path(config["data"]["processed_dir"]) / "model_dataset.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        model_df.reset_index().to_csv(out, index=False)
        print(f"Wrote {out}: {len(model_df):,} rows, {len(features)} features, target={target_col}")
        return

    # backtest / train
    backtest.main(config, force=args.force_download)


if __name__ == "__main__":
    main()
