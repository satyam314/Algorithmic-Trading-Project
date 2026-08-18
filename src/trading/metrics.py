"""Risk and performance metrics computed from a series of periodic returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Cumulative growth of one unit of capital."""
    return initial * (1.0 + returns.fillna(0.0)).cumprod()


def total_return(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    return float(curve.iloc[-1] - 1.0) if len(curve) else 0.0


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate."""
    n = len(returns)
    if n == 0:
        return 0.0
    growth = 1.0 + total_return(returns)
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized standard deviation of returns."""
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualized Sharpe ratio. ``risk_free`` is an annual rate (0.04 = 4%)."""
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free / periods_per_year
    sigma = excess.std(ddof=1)
    if sigma == 0 or np.isnan(sigma):
        return 0.0
    return float(excess.mean() / sigma * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Sharpe variant that penalizes downside deviation only."""
    excess = returns - risk_free / periods_per_year
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside**2).mean())
    if dd == 0 or np.isnan(dd):
        # No downside at all: infinite by definition when the mean is positive.
        return float("inf") if excess.mean() > 0 else 0.0
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def drawdown(returns: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak of the equity curve.

    The starting capital counts as the first peak, so a strategy that loses money
    out of the gate is correctly shown as underwater.
    """
    curve = equity_curve(returns)
    peak = curve.cummax().clip(lower=1.0)
    return curve / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough loss, as a negative fraction."""
    dd = drawdown(returns)
    return float(dd.min()) if len(dd) else 0.0


def max_drawdown_duration(returns: pd.Series) -> int:
    """Longest stretch of bars spent below a previous equity peak."""
    dd = drawdown(returns)
    longest = current = 0
    for value in dd.to_numpy():
        current = current + 1 if value < 0 else 0
        longest = max(longest, current)
    return int(longest)


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """CAGR per unit of maximum drawdown."""
    mdd = abs(max_drawdown(returns))
    return float(cagr(returns, periods_per_year) / mdd) if mdd else 0.0


def hit_rate(returns: pd.Series) -> float:
    """Share of active bars with a positive return."""
    active = returns[returns != 0.0]
    return float((active > 0).mean()) if len(active) else 0.0


def exposure(positions: pd.Series) -> float:
    """Average absolute capital deployed (1.0 = always fully invested)."""
    return float(positions.abs().mean()) if len(positions) else 0.0


def turnover(positions: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized sum of position changes; 2.0 means the book turns over twice a year."""
    if len(positions) < 2:
        return 0.0
    traded = positions.diff().abs().sum()
    return float(traded * periods_per_year / len(positions))


def trade_count(positions: pd.Series) -> int:
    """Number of round-trip entries (flat/short -> long transitions)."""
    active = (positions.abs() > 1e-9).astype(int)
    return int((active.diff() > 0).sum())


def summarize(
    returns: pd.Series,
    positions: pd.Series | None = None,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict[str, float]:
    """All headline metrics for one return stream, keyed by metric name."""
    stats = {
        "total_return": total_return(returns),
        "cagr": cagr(returns, periods_per_year),
        "volatility": annualized_volatility(returns, periods_per_year),
        "sharpe": sharpe_ratio(returns, risk_free, periods_per_year),
        "sortino": sortino_ratio(returns, risk_free, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "max_dd_days": float(max_drawdown_duration(returns)),
        "calmar": calmar_ratio(returns, periods_per_year),
        "hit_rate": hit_rate(returns),
    }
    if positions is not None:
        stats |= {
            "exposure": exposure(positions),
            "turnover": turnover(positions, periods_per_year),
            "trades": float(trade_count(positions)),
        }
    return stats


PERCENT_METRICS = {
    "total_return",
    "cagr",
    "volatility",
    "max_drawdown",
    "hit_rate",
    "exposure",
}


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Human-readable copy of a metrics table: percentages as %, ratios to 2dp."""
    out = table.copy()
    for column in out.columns:
        if column in PERCENT_METRICS:
            out[column] = out[column].map(lambda v: f"{v:.1%}")
        elif column in {"max_dd_days", "trades"}:
            out[column] = out[column].map(lambda v: f"{v:,.0f}")
        else:
            out[column] = out[column].map(lambda v: f"{v:.2f}")
    return out
