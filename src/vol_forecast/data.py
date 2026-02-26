from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ETF_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "XLB",
    "XLC",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLRE",
    "XLU",
    "XLV",
    "XLY",
]

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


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
    out["Date"] = pd.to_datetime(out["Date"], utc=False).dt.tz_localize(None)
    return out


def load_cached_csv(path: str | Path, ticker: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return _normalize_ohlcv(df, ticker)


def download_ticker(
    ticker: str,
    start: str,
    end: str,
    raw_dir: str | Path,
    force: bool = False,
) -> pd.DataFrame:
    raw_path = Path(raw_dir) / f"{ticker}.csv"
    if raw_path.exists() and not force:
        return load_cached_csv(raw_path, ticker)

    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for fresh downloads. Install with `pip install -e .[data]` "
            "or place CSV files under data/raw/."
        ) from exc

    raw_path.parent.mkdir(parents=True, exist_ok=True)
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
    normalized = _normalize_ohlcv(df, ticker)
    normalized.to_csv(raw_path, index=False)
    return normalized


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


def load_universe(
    tickers: Iterable[str],
    start: str,
    end: str,
    raw_dir: str | Path,
    force_download: bool = False,
) -> pd.DataFrame:
    frames = [
        download_ticker(ticker, start, end, raw_dir, force=force_download) for ticker in tickers
    ]
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[(panel["Date"] >= pd.Timestamp(start)) & (panel["Date"] <= pd.Timestamp(end))]
    panel = panel.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    validate_ohlcv(panel)
    return panel


def build_panel(config: dict, force_download: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_cfg = config["data"]
    panel = load_universe(
        tickers=data_cfg.get("universe", ETF_UNIVERSE),
        start=data_cfg["start_date"],
        end=data_cfg["end_date"],
        raw_dir=data_cfg["raw_dir"],
        force_download=force_download,
    )
    if not data_cfg.get("allow_per_etf_history", True):
        counts = panel.groupby("Date")["Ticker"].nunique()
        full_dates = counts[counts == len(data_cfg.get("universe", ETF_UNIVERSE))].index
        panel = panel[panel["Date"].isin(full_dates)].copy()

    panel["Date"] = pd.to_datetime(panel["Date"])
    panel = panel.set_index(["Date", "Ticker"]).sort_index()
    processed_path = Path(data_cfg["processed_panel"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    panel.reset_index().to_csv(processed_path, index=False)
    return panel, coverage_report(panel.reset_index())


def load_processed_panel(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    validate_ohlcv(df)
    return df.set_index(["Date", "Ticker"]).sort_index()


def save_panel(panel: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.reset_index().to_csv(path, index=False)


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
