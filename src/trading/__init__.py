"""Backtesting momentum, SMAC, RSI and hybrid strategies on daily equity data."""

from . import backtest, data, indicators, metrics, optimize, plots, strategies

__all__ = ["backtest", "data", "indicators", "metrics", "optimize", "plots", "strategies"]
__version__ = "0.1.0"
