"""Tests for the Phase 2 data layer: validation, coverage, provider, manifest."""

from __future__ import annotations

import pandas as pd
import pytest

from vol_forecast.data import (
    assert_complete_coverage,
    build_manifest,
    load_processed_panel,
    make_synthetic_panel,
    resolve_provider,
    save_panel_parquet,
    validate_ohlcv,
)


def _flat(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.reset_index()


# --------------------------------------------------------------------------
# Schema / validation
# --------------------------------------------------------------------------
def test_validate_accepts_clean_panel():
    validate_ohlcv(_flat(make_synthetic_panel(periods=30)))


def test_validate_rejects_duplicate_keys():
    df = _flat(make_synthetic_panel(tickers=("SPY",), periods=10))
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_ohlcv(dup)


def test_validate_rejects_nonpositive_price():
    df = _flat(make_synthetic_panel(tickers=("SPY",), periods=10))
    df.loc[3, "Close"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_ohlcv(df)


def test_validate_rejects_negative_volume():
    df = _flat(make_synthetic_panel(tickers=("SPY",), periods=10))
    df.loc[2, "Volume"] = -1
    with pytest.raises(ValueError, match="Volume"):
        validate_ohlcv(df)


def test_validate_rejects_timezone_aware_dates():
    df = _flat(make_synthetic_panel(tickers=("SPY",), periods=10))
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone"):
        validate_ohlcv(df)


def test_assert_complete_coverage_flags_missing_ticker():
    df = _flat(make_synthetic_panel(tickers=("SPY", "XLF"), periods=10))
    with pytest.raises(ValueError, match="Incomplete ticker coverage"):
        assert_complete_coverage(df, ["SPY", "XLF", "QQQ"])


# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------
def test_resolve_provider_auto_without_creds_uses_fallback(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    cfg = {"data": {"provider": "auto", "fallback_provider": "yfinance"}}
    assert resolve_provider(cfg) == "yfinance"


def test_resolve_provider_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown provider"):
        resolve_provider({"data": {"provider": "bloomberg"}})


# --------------------------------------------------------------------------
# Parquet round-trip
# --------------------------------------------------------------------------
def test_parquet_roundtrip_preserves_panel(tmp_path):
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=40)
    pq = tmp_path / "panel.parquet"
    save_panel_parquet(panel, pq)
    reloaded = load_processed_panel(pq)
    pd.testing.assert_frame_equal(panel, reloaded, check_freq=False)


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def _write_raw(panel: pd.DataFrame, raw_dir) -> list:
    paths = []
    flat = panel.reset_index()
    for ticker, group in flat.groupby("Ticker"):
        p = raw_dir / f"{ticker}.csv"
        group.to_csv(p, index=False)
        paths.append(p)
    return paths


def test_manifest_has_required_fields(tmp_path):
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=30)
    files = _write_raw(panel, tmp_path)
    m = build_manifest(panel.reset_index(), provider="yfinance", files=files)
    for key in ("provider", "universe", "row_count", "date_start", "date_end", "tickers", "files"):
        assert key in m
    assert m["universe"] == ["SPY", "XLF"]
    assert m["row_count"] == 60
    assert set(m["tickers"]) == {"SPY", "XLF"}
    assert all("sha256" in v for v in m["files"].values())


def test_manifest_is_deterministic(tmp_path):
    panel = make_synthetic_panel(tickers=("SPY", "XLF"), periods=30)
    files = _write_raw(panel, tmp_path)
    m1 = build_manifest(panel.reset_index(), provider="yfinance", files=files, retrieved_at=None)
    m2 = build_manifest(panel.reset_index(), provider="yfinance", files=files, retrieved_at=None)
    assert m1 == m2  # content is a pure function of data + file bytes


def test_manifest_retrieved_at_is_isolated(tmp_path):
    """Only retrieved_at should vary between two runs on identical data."""
    panel = make_synthetic_panel(tickers=("SPY",), periods=20)
    files = _write_raw(panel, tmp_path)
    a = build_manifest(panel.reset_index(), provider="yfinance", files=files, retrieved_at="A")
    b = build_manifest(panel.reset_index(), provider="yfinance", files=files, retrieved_at="B")
    assert a["retrieved_at"] == "A" and b["retrieved_at"] == "B"
    a.pop("retrieved_at")
    b.pop("retrieved_at")
    assert a == b
