"""Data provenance and cross-source validation (Phase 17).

The cached dataset comes from yfinance. To give it credibility we (a) check that
the committed cache **reproduces** from the source (re-fetch from yfinance and
compare daily log returns -- catches tampering and silent vendor revisions), and
(b) best-effort cross-check against an independent free source (Stooq).
Comparing *returns* is robust to different adjustment conventions.

A live institutional pull (e.g. Alpaca) is supported by the data layer but
requires the user's own credentials and is not run here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol_forecast.data import _download_stooq, _download_yfinance, load_cached_csv

_SOURCES = {"yfinance_refetch": _download_yfinance, "stooq": _download_stooq}


def compare_returns(cached_close: pd.Series, other_close: pd.Series) -> dict:
    """Compare two adjusted-close series via their daily log returns on the overlap."""
    a = np.log(cached_close).diff()
    b = np.log(other_close).diff()
    joined = pd.concat([a, b], axis=1, keys=["cached", "other"]).dropna()
    if len(joined) < 30:
        return {"n_overlap": int(len(joined)), "return_corr": np.nan, "max_abs_return_diff": np.nan}
    return {
        "n_overlap": int(len(joined)),
        "return_corr": float(joined["cached"].corr(joined["other"])),
        "max_abs_return_diff": float((joined["cached"] - joined["other"]).abs().max()),
    }


def cross_validate(config: dict, tickers: list[str] | None = None) -> pd.DataFrame:
    """Validate the cache against a source re-fetch and an independent source."""
    data_cfg = config["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    tickers = tickers or data_cfg.get("universe", [])[:4]
    start, end = data_cfg["start_date"], data_cfg["end_date"]

    rows = {}
    for tk in tickers:
        cached_path = raw_dir / f"{tk}.csv"
        row: dict = {}
        if not cached_path.exists():
            rows[tk] = {"cached_rows": 0, "note": "no_cached_file"}
            continue
        cached = load_cached_csv(cached_path, tk).set_index("Date")["Adj Close"].sort_index()
        row["cached_rows"] = int(len(cached))
        for name, fetch in _SOURCES.items():
            try:
                other = fetch(tk, start, end).set_index("Date")["Adj Close"].sort_index()
                cmp = compare_returns(cached, other)
                row[f"{name}_corr"] = cmp["return_corr"]
                row[f"{name}_maxdiff"] = cmp["max_abs_return_diff"]
                row[f"{name}_status"] = "ok"
            except Exception as exc:  # noqa: BLE001 - network/source issues are non-fatal
                row[f"{name}_corr"] = np.nan
                row[f"{name}_maxdiff"] = np.nan
                row[f"{name}_status"] = f"unavailable ({type(exc).__name__})"
        rows[tk] = row
    return pd.DataFrame(rows).T


def write_data_md(config: dict, validation: pd.DataFrame) -> Path:
    data_cfg = config["data"]
    manifest_path = Path(data_cfg.get("manifest", "data/processed/manifest.json"))
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def _min_corr(col: str) -> float:
        if col in validation:
            vals = pd.to_numeric(validation[col], errors="coerce").dropna()
            return float(vals.min()) if len(vals) else float("nan")
        return float("nan")

    repro = _min_corr("yfinance_refetch_corr")
    md = f"""# Data Provenance & Lineage

## Source

- Primary provider: **yfinance** (adjusted daily OHLCV), cached under
  `data/raw/*.csv`. Alpaca is supported by the data layer and preferred when
  `ALPACA_API_KEY`/`ALPACA_SECRET_KEY` are set, but a live Alpaca pull requires
  your own credentials and is not performed in this repo.
- Requested range: {data_cfg.get("start_date")} to {data_cfg.get("end_date")}.
- Price policy: raw OHLC for range-based estimators (Garman-Klass, Parkinson);
  adjusted close for return-style features and the squared-return target.

## Manifest

`{manifest_path.as_posix()}` records the provider, retrieval timestamp, per-file
SHA-256 hashes, row counts, and coverage. Rows: **{manifest.get("row_count", "?")}**,
covering **{manifest.get("date_start", "?")}** to **{manifest.get("date_end", "?")}**.

## Validation

Two checks on a sample of tickers (comparing daily log returns, which are robust
to adjustment differences):

1. **Reproducibility** — re-fetch from the source (yfinance) and confirm the
   cache matches. Minimum return correlation across the sample: **{repro:.4f}**.
2. **Independent cross-source (Stooq)** — best effort; Stooq now gates automated
   requests, so this may report "unavailable" from CI/sandbox environments.

{validation.round(6).to_markdown()}

## Reproduce

```bash
python scripts/verify_data.py --config configs/default.yaml
```
"""
    out = Path("DATA.md")
    out.write_text(md, encoding="utf-8")
    return out


def run_provenance(config: dict) -> pd.DataFrame:
    validation = cross_validate(config)
    reports_dir = Path(config.get("training", {}).get("reports_dir", "reports"))
    (reports_dir / "tables").mkdir(parents=True, exist_ok=True)
    validation.to_csv(reports_dir / "tables" / "data_validation.csv")
    write_data_md(config, validation)
    return validation
