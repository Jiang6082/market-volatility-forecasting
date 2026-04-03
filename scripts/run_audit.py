"""Run the leakage & robustness audit and write AUDIT.md (Phase 9).

python scripts/run_audit.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (side effect: puts src/ on sys.path)
from vol_forecast.audit import run_audit
from vol_forecast.data import load_config


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    result = run_audit(load_config(args.config))
    for check in result["checks"]:
        status = (
            "PASS"
            if check.get("passed") is True
            else "FAIL"
            if check.get("passed") is False
            else "diag"
        )
        print(f"[{status}] {check['name']}")
