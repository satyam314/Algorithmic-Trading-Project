"""Vectorized daily backtester with transaction costs and slippage.

Timing convention (the thing that makes or breaks a backtest): a strategy sees
bar *t* only after it closes, so its target position is applied to the return of
bar *t+1*. Positions are therefore shifted one bar before being multiplied by
returns, which removes look-ahead bias by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import pandas as pd

from . import metrics as m
from . import strategies as st


@dataclass
class BacktestResult:
    name: str
    params: dict = field(default_factory=dict)
    positions: pd.Series = field(default_factory=pd.Series)  # position actually held
    gross_returns: pd.Series = field(default_factory=pd.Series)
    costs: pd.Series = field(default_factory=pd.Series)
    returns: pd.Series = field(default_factory=pd.Series)  # net of costs
    equity: pd.Series = field(default_factory=pd.Series)
    stats: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        if not self.params:
            return self.name
        inner = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({inner})"

    def to_frame(self) -> pd.DataFrame:
        """Per-bar audit trail: position, gross return, cost, net return, equity."""
        return pd.DataFrame(
            {
                "position": self.positions,
                "gross_return": self.gross_returns,
                "cost": self.costs,
                "net_return": self.returns,
                "equity": self.equity,
            }
        )


def run(
    prices: pd.DataFrame,
    strategy: str | Callable[[pd.DataFrame], pd.Series],
    params: Mapping | None = None,
    cost_bps: float = 5.0,
    slippage_bps: float = 2.0,
    risk_free: float = 0.0,
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    """Backtest one strategy.

    ``cost_bps`` is commission/fees and ``slippage_bps`` the assumed execution
    shortfall; both are charged per unit of position change, so a full 0 -> 1
    entry at 5 + 2 bps costs 7 bps of capital.
    """
    params = dict(params or {})
    if isinstance(strategy, str):
        name = strategy
        signal = st.build(name, **params)(prices)
    else:
        name = getattr(strategy, "__name__", "custom")
        signal = strategy(prices)

    market_returns = prices["close"].pct_change().fillna(0.0)
    positions = signal.shift(1).fillna(0.0)  # traded at the next bar, no look-ahead

    gross = positions * market_returns
    traded = positions.diff().abs().fillna(positions.abs())
    costs = traded * (cost_bps + slippage_bps) / 10_000.0
    net = gross - costs

    equity = m.equity_curve(net, initial=initial_capital)
    stats = m.summarize(net, positions=positions, risk_free=risk_free)
    stats["final_equity"] = float(equity.iloc[-1]) if len(equity) else initial_capital

    return BacktestResult(
        name=name,
        params=params,
        positions=positions,
        gross_returns=gross,
        costs=costs,
        returns=net,
        equity=equity,
        stats=stats,
    )


def run_many(
    prices: pd.DataFrame,
    specs: Mapping[str, Mapping] | None = None,
    **kwargs,
) -> dict[str, BacktestResult]:
    """Backtest several strategies. ``specs`` maps strategy name -> parameter dict."""
    specs = specs or {name: {} for name in st.REGISTRY}
    return {name: run(prices, name, params, **kwargs) for name, params in specs.items()}


def summary_table(results: Mapping[str, BacktestResult]) -> pd.DataFrame:
    """Metrics table, one row per strategy, sorted by Sharpe ratio."""
    table = pd.DataFrame({name: res.stats for name, res in results.items()}).T
    return table.sort_values("sharpe", ascending=False)


def relative_to_baseline(
    results: Mapping[str, BacktestResult], baseline: str = "buy_and_hold"
) -> pd.DataFrame:
    """Uplift of each strategy over ``baseline`` for the headline metrics.

    Returns are compared as percentage-point differences, Sharpe as a ratio
    difference, and drawdown as the reduction in depth (positive = shallower).
    """
    if baseline not in results:
        raise KeyError(f"baseline {baseline!r} not among results {sorted(results)}")
    base = results[baseline].stats
    rows = {}
    for name, res in results.items():
        if name == baseline:
            continue
        s = res.stats
        rows[name] = {
            "total_return_pp": (s["total_return"] - base["total_return"]) * 100,
            "total_return_uplift": (
                (s["total_return"] - base["total_return"]) / abs(base["total_return"])
                if base["total_return"]
                else float("nan")
            ),
            "cagr_pp": (s["cagr"] - base["cagr"]) * 100,
            "sharpe_delta": s["sharpe"] - base["sharpe"],
            "vol_pp": (s["volatility"] - base["volatility"]) * 100,
            # Drawdowns are negative, so a shallower one gives a positive number.
            "drawdown_reduction_pp": (s["max_drawdown"] - base["max_drawdown"]) * 100,
        }
    return pd.DataFrame(rows).T.sort_values("sharpe_delta", ascending=False)


def split(prices: pd.DataFrame, train_frac: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological in-sample / out-of-sample split (no shuffling — this is a time series)."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    cut = int(len(prices) * train_frac)
    return prices.iloc[:cut].copy(), prices.iloc[cut:].copy()
