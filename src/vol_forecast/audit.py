"""Leakage and robustness audit (Phase 9).

Each check returns a small dict with a ``passed`` flag (where a pass/fail is
meaningful) plus the numbers behind it. ``run_audit`` runs them and writes
AUDIT.md. Expensive re-fits are kept to a light model set so the audit runs in
a reasonable time; the checks that only slice saved predictions are cheap.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from vol_forecast import evaluation as ev
from vol_forecast.backtest import walk_forward_predict
from vol_forecast.data import make_synthetic_panel
from vol_forecast.dataset import build_model_frame
from vol_forecast.features import assert_no_future_feature_leakage
from vol_forecast.metrics import qlike
from vol_forecast.models.linear import RidgeModel
from vol_forecast.splits import expanding_walk_forward_splits
from vol_forecast.targets import add_targets

_LIGHT = ["persistence", "ridge"]  # light model set for re-fit-based checks


def _light_config(config: dict, **overrides) -> dict:
    cfg = copy.deepcopy(config)
    cfg.setdefault("models", {})["enabled"] = _LIGHT
    for k, v in overrides.items():
        cfg["splits"]["expanding"][k] = v
    return cfg


# ---------------------------------------------------------------------------
# 1. Future-data perturbation (features at t invariant to future rows)
# ---------------------------------------------------------------------------
def check_future_perturbation() -> dict:
    panel = add_targets(make_synthetic_panel(tickers=("SPY", "XLF", "XLE"), periods=200))
    try:
        assert_no_future_feature_leakage(panel, {"features": {}}, ticker="XLF", date_position=120)
        return {"name": "future_perturbation", "passed": True, "detail": "features at t unchanged"}
    except AssertionError as exc:  # pragma: no cover - would signal a real leak
        return {"name": "future_perturbation", "passed": False, "detail": str(exc)}


# ---------------------------------------------------------------------------
# 2. Label-shuffle: performance must collapse to ~naive when labels are shuffled
# ---------------------------------------------------------------------------
def check_label_shuffle(config: dict) -> dict:
    model_df, features, target_col = build_model_frame(config)
    fold = expanding_walk_forward_splits(model_df, config)[-1]

    real = RidgeModel().fit(fold.train, fold.validation, features, target_col, config)
    real_q = qlike(fold.test[target_col], real.predict(fold.test, features))

    shuffled = fold.train.copy()
    rng = np.random.default_rng(0)
    shuffled[target_col] = rng.permutation(shuffled[target_col].to_numpy())
    fake = RidgeModel().fit(shuffled, fold.validation, features, target_col, config)
    fake_q = qlike(fold.test[target_col], fake.predict(fold.test, features))

    return {
        "name": "label_shuffle",
        "passed": bool(fake_q > real_q),
        "real_qlike": float(real_q),
        "shuffled_qlike": float(fake_q),
        "detail": "shuffling training labels worsens QLIKE (no spurious signal)",
    }


# ---------------------------------------------------------------------------
# 3. Random-split vs walk-forward (cautionary diagnostic; random split invalid)
# ---------------------------------------------------------------------------
def check_random_split_diagnostic(config: dict) -> dict:
    model_df, features, target_col = build_model_frame(config)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(model_df))
    cut = int(len(idx) * 0.7)
    train = model_df.iloc[idx[:cut]]
    test = model_df.iloc[idx[cut:]]
    model = RidgeModel().fit(train, train, features, target_col, config)
    random_q = qlike(test[target_col], model.predict(test, features))
    return {
        "name": "random_split_diagnostic",
        "passed": None,  # diagnostic only
        "random_split_qlike": float(random_q),
        "detail": "Random-split QLIKE is a CAUTIONARY diagnostic only; it peeks at "
        "the future and must never be reported as a real result.",
    }


# ---------------------------------------------------------------------------
# 4/5. Alternative targets and refit frequencies (light re-runs)
# ---------------------------------------------------------------------------
def check_alternative_targets(config: dict) -> dict:
    out = {}
    for primary in ["garman_klass", "parkinson", "squared_return"]:
        cfg = _light_config(config)
        cfg["target"] = {**cfg.get("target", {}), "primary": primary}
        model_df, features, target_col = build_model_frame(cfg)
        preds = walk_forward_predict(model_df, features, target_col, cfg)
        out[primary] = {
            m: float(qlike(preds["y_true"], preds[m])) for m in ["persistence", "ridge"]
        }
    return {"name": "alternative_targets", "passed": None, "qlike": out}


def check_refit_frequency(config: dict) -> dict:
    out = {}
    for label, months in [("quarterly", 3), ("monthly", 1)]:
        cfg = _light_config(config, test_months=months, step_months=months)
        model_df, features, target_col = build_model_frame(cfg)
        preds = walk_forward_predict(model_df, features, target_col, cfg)
        out[label] = {m: float(qlike(preds["y_true"], preds[m])) for m in ["persistence", "ridge"]}
    return {"name": "refit_frequency", "passed": None, "qlike": out}


# ---------------------------------------------------------------------------
# 6/7. 2020 excluded / only-2020, and per-ticker vs pooled (from saved preds)
# ---------------------------------------------------------------------------
def check_2020_regime(preds: pd.DataFrame, models: list[str]) -> dict:
    ex = preds[preds["year"] != 2020]
    only = preds[preds["year"] == 2020]
    return {
        "name": "covid_2020_regime",
        "passed": None,
        "excluding_2020": {m: float(qlike(ex["y_true"], ex[m])) for m in models},
        "only_2020": {m: float(qlike(only["y_true"], only[m])) for m in models}
        if len(only)
        else {},
    }


def check_per_ticker_spread(preds: pd.DataFrame, best: str) -> dict:
    per = ev.by_ticker(preds, [best])[best]
    return {
        "name": "per_ticker_vs_pooled",
        "passed": None,
        "pooled_qlike": float(qlike(preds["y_true"], preds[best])),
        "per_ticker_min": float(per.min()),
        "per_ticker_max": float(per.max()),
        "detail": "Per-ticker QLIKE spread around the pooled figure.",
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_audit(config: dict) -> dict:
    reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
    preds = ev.load_predictions(str(reports_dir / "predictions.parquet"))
    models = ev.model_columns(preds)
    best = str(ev.overall_table(preds, models).index[0])

    checks = [
        check_future_perturbation(),
        check_label_shuffle(config),
        check_random_split_diagnostic(config),
        check_alternative_targets(config),
        check_refit_frequency(config),
        check_2020_regime(preds, models),
        check_per_ticker_spread(preds, best),
    ]
    md = _audit_markdown(checks, best)
    Path("AUDIT.md").write_text(md, encoding="utf-8")
    return {"checks": checks, "best_model": best}


def _fmt(value) -> str:
    if isinstance(value, dict):
        return "; ".join(f"{k}: {v}" for k, v in value.items())
    return str(value)


def _audit_markdown(checks: list[dict], best: str) -> str:
    lines = [
        "# Leakage & Robustness Audit",
        "",
        "_Generated by `python scripts/run_audit.py`. Each check either passes a",
        "hard invariant or is a labelled diagnostic._",
        "",
        f"Best out-of-sample model (QLIKE): **{best}**.",
        "",
        "## Summary",
        "",
        "| check | result |",
        "|-------|--------|",
    ]
    for c in checks:
        status = (
            "PASS"
            if c.get("passed") is True
            else "FAIL"
            if c.get("passed") is False
            else "diagnostic"
        )
        lines.append(f"| {c['name']} | {status} |")
    lines += ["", "## Details", ""]

    hard_pass = all(c["passed"] for c in checks if c.get("passed") is not None)
    for c in checks:
        lines.append(f"### {c['name']}")
        for k, v in c.items():
            if k == "name":
                continue
            lines.append(f"- **{k}**: {_fmt(v)}")
        lines.append("")

    lines += [
        "## Verdict",
        "",
        f"All hard leakage invariants passed: **{hard_pass}**.",
        "",
        "- Future-data perturbation and label-shuffle are the two hard leakage",
        "  gates; both must pass. The random-split figure is shown only as a",
        "  cautionary contrast and is never a valid result.",
        "- Alternative targets, refit frequencies, the 2020 regime, and per-ticker",
        "  vs pooled spreads are robustness diagnostics, not pass/fail gates.",
    ]
    return "\n".join(lines)
