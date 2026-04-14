"""Freeze results and write the model card + resume evidence (Phase 10).

Reads the generated tables in reports/tables and writes:
- reports/frozen_results.json  (metrics + dataset/code SHA-256 hashes)
- MODEL_CARD.md                (card for the best out-of-sample model)
- RESUME_EVIDENCE.md           (each claim -> supporting artifact)

    python scripts/package.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.data import load_config
from vol_forecast.packaging import run_packaging


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    out = run_packaging(load_config(args.config))
    for k, v in out.items():
        print(f"{k}: {v}")
