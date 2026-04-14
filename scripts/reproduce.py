"""End-to-end reproduction: data -> dataset -> backtest -> report -> audit -> package.

Runs the whole pipeline from cached data (or a fresh download) on CPU.

    python scripts/reproduce.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast import backtest
from vol_forecast.audit import run_audit
from vol_forecast.data import load_config
from vol_forecast.packaging import run_packaging
from vol_forecast.reporting import run_evaluation


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def main() -> None:
    config = load_config(_parse().config)
    print("[1/4] Walk-forward backtest ...")
    backtest.main(config)
    print("\n[2/4] Evaluation report ...")
    run_evaluation(config)
    print("\n[3/4] Leakage & robustness audit ...")
    run_audit(config)
    print("\n[4/4] Freeze results + model card + resume evidence ...")
    out = run_packaging(config)
    print("\nDone. Key artifacts:")
    print(" - RESULTS.md, AUDIT.md, MODEL_CARD.md, RESUME_EVIDENCE.md")
    print(
        f" - reports/frozen_results.json (code {out['code_sha256'][:12]}..., "
        f"data {out['dataset_sha256'][:12]}...)"
    )


if __name__ == "__main__":
    main()
