"""Phase 9 audit: hard leakage gates and report assembly (synthetic/fast)."""

from __future__ import annotations

from vol_forecast.audit import _audit_markdown, check_future_perturbation


def test_future_perturbation_gate_passes():
    result = check_future_perturbation()
    assert result["name"] == "future_perturbation"
    assert result["passed"] is True


def test_audit_markdown_reports_hard_gates():
    checks = [
        {"name": "future_perturbation", "passed": True, "detail": "ok"},
        {"name": "label_shuffle", "passed": True, "real_qlike": 0.30, "shuffled_qlike": 0.40},
        {"name": "random_split_diagnostic", "passed": None, "random_split_qlike": 0.30},
    ]
    md = _audit_markdown(checks, best="mlp")
    assert "All hard leakage invariants passed: **True**" in md
    assert "future_perturbation" in md and "label_shuffle" in md
    assert "diagnostic" in md  # random-split labelled as diagnostic, not a gate
