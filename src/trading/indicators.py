"""Technical indicators. Every function is causal: value at t uses data up to t only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (recursive form, no look-ahead)."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def roc(series: pd.Series, window: int) -> pd.Series:
    """Rate of change over ``window`` bars, i.e. raw price momentum."""
    return series.pct_change(window)


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index in [0, 100].

    Gains and losses are smoothed with alpha = 1/window, matching the original
    formulation rather than the simple-average approximation.
    """
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - 100 / (1 + rs)
    # All-gain windows give avg_loss == 0 -> RSI 100 by definition.
    return out.where(avg_loss != 0.0, 100.0).where(avg_gain.notna())


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average true range, Wilder-smoothed."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def realized_vol(returns: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    """Annualized rolling standard deviation of returns."""
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)


def crossover(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """+1 on the bar fast crosses above slow, -1 on a cross below, else 0."""
    above = (fast > slow).astype("float")
    above[fast.isna() | slow.isna()] = np.nan
    return above.diff().fillna(0.0)
