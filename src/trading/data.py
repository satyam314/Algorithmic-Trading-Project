"""Price data loading: on-disk CSV cache, Yahoo Finance download, offline fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class DataRequest:
    ticker: str = "MSFT"
    start: str = "2013-01-01"
    end: str = "2023-12-31"

    @property
    def cache_name(self) -> str:
        return f"{self.ticker.upper()}_{self.start}_{self.end}.csv"


def _cache_path(req: DataRequest, cache_dir: Path) -> Path:
    return Path(cache_dir) / req.cache_name


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case OHLCV columns, sorted DatetimeIndex, no missing closes."""
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance returns (field, ticker) columns; keep the field level.
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).lower().replace(" ", "_") for c in df.columns})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"price data is missing columns: {missing}")
    df = df.loc[:, COLUMNS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


def download(req: DataRequest) -> pd.DataFrame:
    """Fetch split/dividend-adjusted daily bars from Yahoo Finance."""
    import yfinance as yf  # imported lazily so offline use needs no network stack

    raw = yf.download(
        req.ticker,
        start=req.start,
        end=req.end,
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"no data returned for {req.ticker} ({req.start} -> {req.end})")
    return _normalize(raw)


def synthetic(req: DataRequest, seed: int = 7) -> pd.DataFrame:
    """Geometric-Brownian-motion bars, so the pipeline runs with no network.

    Drift and volatility are set near large-cap-equity levels; the series has no
    forecasting value and exists only to exercise the code paths.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(req.start, req.end, name="date")
    n = len(dates)
    mu, sigma = 0.12 / 252, 0.28 / np.sqrt(252)
    rets = rng.normal(mu, sigma, n)
    # Mild autocorrelation so trend-following has something to find.
    rets = pd.Series(rets).ewm(span=3).mean().to_numpy() * 1.6
    close = 30.0 * np.exp(np.cumsum(rets))
    intraday = np.abs(rng.normal(0, 0.008, n)) * close
    frame = pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.003, n)),
            "high": close + intraday,
            "low": close - intraday,
            "close": close,
            "volume": rng.integers(15_000_000, 45_000_000, n).astype(float),
        },
        index=dates,
    )
    return _normalize(frame)


def load_prices(
    ticker: str = "MSFT",
    start: str = "2013-01-01",
    end: str = "2023-12-31",
    cache_dir: Path | str = DEFAULT_CACHE,
    refresh: bool = False,
    offline: bool = False,
) -> pd.DataFrame:
    """Return daily OHLCV bars, preferring the CSV cache over a fresh download.

    With ``offline=True`` (or when the download fails and no cache exists) a
    synthetic series is generated instead, so every command remains runnable.
    """
    req = DataRequest(ticker.upper(), start, end)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(req, cache_dir)

    if path.exists() and not refresh:
        cached = pd.read_csv(path, index_col=0, parse_dates=True)
        return _normalize(cached)

    if offline:
        prices = synthetic(req)
    else:
        try:
            prices = download(req)
        except Exception as exc:  # network down, rate limited, bad ticker
            print(f"[data] download failed ({exc}); falling back to synthetic prices")
            prices = synthetic(req)

    prices.to_csv(path)
    return prices


def trading_days(prices: pd.DataFrame) -> int:
    return len(prices)
