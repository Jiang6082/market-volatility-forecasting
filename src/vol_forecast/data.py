"""Provider-agnostic adjusted daily OHLCV data layer.

Responsibilities:
- Fetch adjusted daily OHLCV from a configurable provider (Alpaca preferred when
  credentials exist, otherwise a clearly-labelled yfinance fallback; cached CSVs
  under ``data/raw`` make reruns work offline).
- Validate the panel: unique ``(Date, Ticker)`` keys, monotonic dates, strictly
  positive prices, non-negative volume, OHLC sanity, complete ticker coverage,
  and timezone-naive dates (fail loudly otherwise).
- Persist raw data unchanged (CSV) and the processed panel in Parquet, plus a
  deterministic SHA-256 manifest describing provenance and coverage.
- Idempotent reruns: cached raw files are reused unless ``force`` is set.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Default universe: 14 US equity + sector ETFs (master-plan spec).
ETF_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLP",
    "XLY",
    "XLU",
    "XLB",
    "XLRE",
]

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

VALID_PROVIDERS = {"auto", "alpaca", "yfinance", "stooq", "csv"}


@dataclass(frozen=True)
class CoverageRow:
    ticker: str
    start: pd.Timestamp
    end: pd.Timestamp
    rows: int
    expected_business_days: int
    coverage_pct: float
    missing_values: int


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ---------------------------------------------------------------------------
# Normalisation & schema
# ---------------------------------------------------------------------------
def _normalize_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] if isinstance(col, tuple) else col for col in out.columns]
    out = out.reset_index()
    date_col = "Date" if "Date" in out.columns else out.columns[0]
    out = out.rename(columns={date_col: "Date"})
    if "Adj Close" not in out.columns and "Close" in out.columns:
        out["Adj Close"] = out["Close"]
    out["Ticker"] = ticker
    keep = ["Date", "Ticker", *OHLCV_COLUMNS]
    missing = [col for col in keep if col not in out.columns]
    if missing:
        raise ValueError(f"{ticker}: missing required columns {missing}")
    out = out[keep]
    parsed = pd.to_datetime(out["Date"], errors="raise")
    # Fail loudly on timezone ambiguity: daily bars must be tz-naive.
    if getattr(parsed.dt, "tz", None) is not None:
        raise ValueError(
            f"{ticker}: timezone-aware timestamps detected; daily OHLCV must be "
            "timezone-naive (calendar dates). Refusing to guess a timezone."
        )
    out["Date"] = parsed.dt.normalize()
    return out


def load_cached_csv(path: str | Path, ticker: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return _normalize_ohlcv(df, ticker)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
def resolve_provider(config: dict) -> str:
    """Decide which provider to use.

    ``auto`` prefers Alpaca when the SDK and credentials are available, and
    otherwise uses the configured fallback (default: yfinance).
    """
    data_cfg = config.get("data", {})
    requested = str(data_cfg.get("provider", "auto")).lower()
    if requested not in VALID_PROVIDERS:
        raise ValueError(
            f"Unknown provider {requested!r}; expected one of {sorted(VALID_PROVIDERS)}"
        )
    if requested != "auto":
        return requested
    if _alpaca_available(config):
        return "alpaca"
    return str(data_cfg.get("fallback_provider", "yfinance")).lower()


def _alpaca_available(config: dict) -> bool:
    alpaca_cfg = config.get("data", {}).get("alpaca", {})
    key = os.environ.get(alpaca_cfg.get("api_key_env", "ALPACA_API_KEY"), "")
    secret = os.environ.get(alpaca_cfg.get("api_secret_env", "ALPACA_SECRET_KEY"), "")
    if not (key and secret):
        return False
    try:
        import alpaca  # noqa: F401
    except ImportError:
        return False
    return True


def _download_alpaca(ticker: str, start: str, end: str, config: dict) -> pd.DataFrame:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    alpaca_cfg = config.get("data", {}).get("alpaca", {})
    key = os.environ[alpaca_cfg.get("api_key_env", "ALPACA_API_KEY")]
    secret = os.environ[alpaca_cfg.get("api_secret_env", "ALPACA_SECRET_KEY")]
    client = StockHistoricalDataClient(key, secret)
    request = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=TimeFrame.Day,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
        adjustment="all",
    )
    bars = client.get_stock_bars(request).df
    if bars.empty:
        raise ValueError(f"Alpaca returned no data for {ticker}")
    bars = bars.reset_index()
    bars = bars.rename(
        columns={
            "timestamp": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    bars["Date"] = pd.to_datetime(bars["Date"]).dt.tz_localize(None)
    bars["Adj Close"] = bars["Close"]  # Alpaca 'all' adjustment already applied
    return _normalize_ohlcv(bars, ticker)


def _download_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for fresh downloads. Install with `pip install -e .[data]` "
            "or place CSV files under data/raw/."
        ) from exc

    df = yf.download(
        ticker,
        start=start,
        end=(pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    return _normalize_ohlcv(df, ticker)


def _download_stooq(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily OHLCV from Stooq (free, no key). Split-adjusted close is used
    as Adj Close. Independent second source, used for cross-validation."""
    import io
    import urllib.request

    symbol = f"{ticker.lower()}.us"
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as resp:  # noqa: S310 - fixed https host
        text = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError(f"Stooq returned no usable data for {ticker}")
    df["Adj Close"] = df["Close"]  # Stooq close is already split-adjusted
    df["Ticker"] = ticker
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[(df["Date"] >= pd.Timestamp(start)) & (df["Date"] <= pd.Timestamp(end))]
    if df.empty:
        raise ValueError(f"Stooq returned no rows in range for {ticker}")
    return _normalize_ohlcv(df, ticker)


def download_ticker(
    ticker: str,
    start: str,
    end: str,
    raw_dir: str | Path,
    force: bool = False,
    provider: str = "yfinance",
    config: dict | None = None,
) -> pd.DataFrame:
    """Fetch one ticker, reusing the cached CSV unless ``force`` is set.

    Idempotent: an existing ``data/raw/<ticker>.csv`` is reused as-is. On a fresh
    fetch the requested provider is tried first; Alpaca failures fall back to
    yfinance so local development keeps working.
    """
    raw_path = Path(raw_dir) / f"{ticker}.csv"
    if raw_path.exists() and not force:
        return load_cached_csv(raw_path, ticker)

    config = config or {}
    if provider == "csv":
        raise FileNotFoundError(
            f"provider='csv' but no cached file at {raw_path}. Place a CSV there first."
        )
    if provider == "alpaca":
        try:
            normalized = _download_alpaca(ticker, start, end, config)
        except Exception as exc:  # noqa: BLE001 - fall back and keep going
            print(f"[data] Alpaca fetch failed for {ticker} ({exc}); falling back to yfinance.")
            normalized = _download_yfinance(ticker, start, end)
    elif provider == "stooq":
        normalized = _download_stooq(ticker, start, end)
    else:
        normalized = _download_yfinance(ticker, start, end)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(raw_path, index=False)
    return normalized


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_ohlcv(df: pd.DataFrame) -> None:
    required = {"Date", "Ticker", *OHLCV_COLUMNS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    duplicated = df.duplicated(["Date", "Ticker"])
    if duplicated.any():
        dupes = df.loc[duplicated, ["Date", "Ticker"]].head().to_dict("records")
        raise ValueError(f"Duplicate Date/Ticker rows detected, examples: {dupes}")

    if df[["Date", "Ticker"]].isna().any().any():
        raise ValueError("Date and Ticker must be non-null")

    if isinstance(df["Date"].dtype, pd.DatetimeTZDtype):
        raise ValueError("Date column must be timezone-naive; timezone-aware dates are ambiguous")

    numeric = df[OHLCV_COLUMNS]
    if numeric.isna().any().any():
        counts = numeric.isna().sum()
        raise ValueError(f"Missing OHLCV values detected: {counts[counts > 0].to_dict()}")

    if (numeric[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).any().any():
        raise ValueError("Prices must be strictly positive")
    if (numeric["Volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (df["High"] < df[["Open", "Low", "Close"]].max(axis=1)).any():
        raise ValueError("High must be at least Open, Low, and Close")
    if (df["Low"] > df[["Open", "High", "Close"]].min(axis=1)).any():
        raise ValueError("Low must be at most Open, High, and Close")

    for ticker, group in df.sort_values(["Ticker", "Date"]).groupby("Ticker"):
        if not group["Date"].is_monotonic_increasing:
            raise ValueError(f"{ticker}: dates are not monotonic increasing")


def assert_complete_coverage(df: pd.DataFrame, requested: Iterable[str]) -> None:
    """Fail loudly if any requested ticker is missing from the panel."""
    present = set(df["Ticker"].unique())
    missing = [t for t in requested if t not in present]
    if missing:
        raise ValueError(f"Incomplete ticker coverage; missing data for: {missing}")


# ---------------------------------------------------------------------------
# Coverage & manifest
# ---------------------------------------------------------------------------
def coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[CoverageRow] = []
    for ticker, group in df.groupby("Ticker", sort=True):
        start = group["Date"].min()
        end = group["Date"].max()
        expected = len(pd.bdate_range(start, end))
        rows.append(
            CoverageRow(
                ticker=ticker,
                start=start,
                end=end,
                rows=len(group),
                expected_business_days=expected,
                coverage_pct=round(len(group) / expected, 4) if expected else np.nan,
                missing_values=int(group[OHLCV_COLUMNS].isna().sum().sum()),
            )
        )
    return pd.DataFrame([row.__dict__ for row in rows])


def file_sha256(path: str | Path) -> str:
    """Streaming SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    panel: pd.DataFrame,
    provider: str,
    files: Iterable[str | Path],
    retrieved_at: str | None = None,
) -> dict:
    """Build a deterministic data manifest.

    Everything except ``retrieved_at`` is a pure function of the panel and the
    on-disk file bytes, so two calls on unchanged inputs are byte-identical
    (see ``tests/test_data_layer.py``).
    """
    panel = panel.reset_index() if "Date" not in panel.columns else panel
    per_ticker = {}
    for ticker, group in panel.groupby("Ticker", sort=True):
        per_ticker[ticker] = {
            "rows": int(len(group)),
            "start": pd.Timestamp(group["Date"].min()).strftime("%Y-%m-%d"),
            "end": pd.Timestamp(group["Date"].max()).strftime("%Y-%m-%d"),
            "missing_values": int(group[OHLCV_COLUMNS].isna().sum().sum()),
        }
    file_hashes = {}
    for f in sorted(str(Path(x).as_posix()) for x in files):
        p = Path(f)
        if p.exists():
            file_hashes[f] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    return {
        "provider": provider,
        "retrieved_at": retrieved_at,
        "universe": sorted(per_ticker),
        "row_count": int(len(panel)),
        "date_start": pd.Timestamp(panel["Date"].min()).strftime("%Y-%m-%d"),
        "date_end": pd.Timestamp(panel["Date"].max()).strftime("%Y-%m-%d"),
        "tickers": per_ticker,
        "files": file_hashes,
    }


def write_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Panel assembly
# ---------------------------------------------------------------------------
def load_universe(
    tickers: Iterable[str],
    start: str,
    end: str,
    raw_dir: str | Path,
    force_download: bool = False,
    provider: str = "yfinance",
    config: dict | None = None,
) -> pd.DataFrame:
    tickers = list(tickers)
    frames = [
        download_ticker(
            ticker, start, end, raw_dir, force=force_download, provider=provider, config=config
        )
        for ticker in tickers
    ]
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[(panel["Date"] >= pd.Timestamp(start)) & (panel["Date"] <= pd.Timestamp(end))]
    panel = panel.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    validate_ohlcv(panel)
    assert_complete_coverage(panel, tickers)
    return panel


def save_panel(panel: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.reset_index().to_csv(path, index=False)


def save_panel_parquet(panel: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.reset_index().to_parquet(path, index=False)


def build_panel(config: dict, force_download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_cfg = config["data"]
    universe = data_cfg.get("universe", ETF_UNIVERSE)
    provider = resolve_provider(config)
    panel = load_universe(
        tickers=universe,
        start=data_cfg["start_date"],
        end=data_cfg["end_date"],
        raw_dir=data_cfg["raw_dir"],
        force_download=force_download,
        provider=provider,
        config=config,
    )
    if not data_cfg.get("allow_per_etf_history", True):
        counts = panel.groupby("Date")["Ticker"].nunique()
        full_dates = counts[counts == len(universe)].index
        panel = panel[panel["Date"].isin(full_dates)].copy()

    panel["Date"] = pd.to_datetime(panel["Date"])
    panel = panel.set_index(["Date", "Ticker"]).sort_index()

    # Persist processed panel: CSV (pipeline/notebook convenience) + Parquet (spec).
    processed_path = Path(data_cfg["processed_panel"])
    save_panel(panel, processed_path)
    parquet_path = data_cfg.get("processed_parquet")
    if parquet_path:
        save_panel_parquet(panel, parquet_path)

    # Deterministic manifest over raw inputs + processed outputs.
    manifest_path = data_cfg.get("manifest")
    if manifest_path:
        raw_files = [Path(data_cfg["raw_dir"]) / f"{t}.csv" for t in universe]
        out_files = [processed_path, *([parquet_path] if parquet_path else [])]
        manifest = build_manifest(
            panel.reset_index(),
            provider=provider,
            files=[*raw_files, *out_files],
            retrieved_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        write_manifest(manifest, manifest_path)

    return panel, coverage_report(panel.reset_index())


def load_processed_panel(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
    else:
        df = pd.read_csv(path, parse_dates=["Date"])
    validate_ohlcv(df)
    return df.set_index(["Date", "Ticker"]).sort_index()


# ---------------------------------------------------------------------------
# Synthetic data (deterministic smoke tests / sample runs)
# ---------------------------------------------------------------------------
def make_synthetic_panel(
    tickers: Iterable[str] = ("SPY", "XLF"),
    periods: int = 120,
    start: str = "2020-01-01",
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods)
    frames = []
    for i, ticker in enumerate(tickers):
        returns = rng.normal(0.0002, 0.01 + i * 0.002, size=periods)
        raw_close = 100 * np.exp(np.cumsum(returns))
        dividend_adjustment = np.linspace(1.0, 0.985 - i * 0.001, periods)
        adj_close = raw_close * dividend_adjustment
        intraday = np.abs(rng.normal(0.01, 0.003, size=periods))
        open_ = raw_close / np.exp(returns / 2)
        high = np.maximum(open_, raw_close) * np.exp(intraday / 2)
        low = np.minimum(open_, raw_close) * np.exp(-intraday / 2)
        volume = rng.integers(1_000_000, 5_000_000, size=periods)
        frames.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "Ticker": ticker,
                    "Open": open_,
                    "High": high,
                    "Low": low,
                    "Close": raw_close,
                    "Adj Close": adj_close,
                    "Volume": volume,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    validate_ohlcv(panel)
    return panel.set_index(["Date", "Ticker"]).sort_index()


def build_sample_panel(config: dict, periods: int = 900) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = make_synthetic_panel(
        tickers=config["data"].get("universe", ETF_UNIVERSE),
        periods=periods,
        start=config["data"]["start_date"],
        seed=int(config["project"].get("random_seed", 42)),
    )
    sample_path = config["data"].get("sample_panel", "data/processed/sample_panel.csv")
    save_panel(panel, sample_path)
    return panel, coverage_report(panel.reset_index())
