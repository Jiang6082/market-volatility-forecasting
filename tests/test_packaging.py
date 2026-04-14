"""Phase 10 packaging: hashing helpers are deterministic."""

from __future__ import annotations

from vol_forecast.packaging import code_hash, dataset_hash


def test_code_hash_is_deterministic_hex():
    a = code_hash()
    b = code_hash()
    assert a == b
    assert len(a) == 64 and all(c in "0123456789abcdef" for c in a)


def test_dataset_hash_returns_string():
    h = dataset_hash({"data": {"manifest": "data/processed/manifest.json"}})
    assert isinstance(h, str) and len(h) > 0
