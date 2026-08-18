"""Parameter search: exhaustive grids, an in-sample/out-of-sample split, and walk-forward.

Optimizing on the full history and reporting the winner is the classic way to
fool yourself. Everything here keeps a clean separation: parameters are chosen
on past data only, and the numbers that get reported come from data the search
never saw.
"""

from __future__ import annotations

from itertools import product
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import backtest as bt
from . import strategies as st


def _grid_for(strategy: str, grid: Mapping[str, Iterable] | None) -> dict[str, list]:
    grid = grid if grid is not None else st.GRIDS.get(strategy)
    if not grid:
        raise KeyError(f"no parameter grid defined for {strategy!r}; pass one explicitly")
    return {k: list(v) for k, v in grid.items()}


def combinations(grid: Mapping[str, Iterable]) -> list[dict]:
    """Cartesian product of a parameter grid as a list of kwargs dicts."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def grid_search(
    prices: pd.DataFrame,
    strategy: str,
    grid: Mapping[str, Iterable] | None = None,
    objective: str = "sharpe",
    min_trades: int = 5,
    **backtest_kwargs,
) -> pd.DataFrame:
    """Score every parameter combination on ``prices``.

    Combinations that are structurally invalid (e.g. fast >= slow) or that trade
    fewer than ``min_trades`` times are dropped — a two-trade backtest has no
    statistical content, however good its Sharpe looks.
    """
    rows = []
    for params in combinations(_grid_for(strategy, grid)):
        try:
            result = bt.run(prices, strategy, params, **backtest_kwargs)
        except ValueError:
            continue  # invalid parameter combination
        if result.stats.get("trades", 0) < min_trades:
            continue
        rows.append(params | result.stats)

    if not rows:
        raise RuntimeError(f"no valid parameter set for {strategy!r} (min_trades={min_trades})")
    table = pd.DataFrame(rows)
    if objective not in table.columns:
        raise KeyError(f"unknown objective {objective!r}; try one of {list(table.columns)}")
    ascending = objective in {"volatility", "max_dd_days"}
    return table.sort_values(objective, ascending=ascending).reset_index(drop=True)


def best_params(table: pd.DataFrame, strategy: str, grid: Mapping | None = None) -> dict:
    """Extract the parameter columns of the top row of a grid-search table.

    Values are cast back to the type used in the grid: pandas widens integer
    windows to float when parameters and metrics share a frame, and a float
    window would be rejected downstream by ``rolling``.
    """
    top = table.iloc[0]
    params = {}
    for key, values in _grid_for(strategy, grid).items():
        value = top[key]
        value = value.item() if hasattr(value, "item") else value
        sample = next((v for v in values if v is not None), None)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            params[key] = None
        elif isinstance(sample, bool):
            params[key] = bool(value)
        elif isinstance(sample, int):
            params[key] = int(round(value))
        else:
            params[key] = value
    return params


def optimize_and_validate(
    prices: pd.DataFrame,
    strategy: str,
    grid: Mapping[str, Iterable] | None = None,
    objective: str = "sharpe",
    train_frac: float = 0.7,
    **backtest_kwargs,
) -> dict:
    """Tune on the first ``train_frac`` of history, report on the untouched remainder."""
    train, test = bt.split(prices, train_frac)
    table = grid_search(train, strategy, grid, objective=objective, **backtest_kwargs)
    params = best_params(table, strategy, grid)
    return {
        "strategy": strategy,
        "params": params,
        "search": table,
        "in_sample": bt.run(train, strategy, params, **backtest_kwargs),
        "out_of_sample": bt.run(test, strategy, params, **backtest_kwargs),
        "train_period": (train.index[0], train.index[-1]),
        "test_period": (test.index[0], test.index[-1]),
    }


def walk_forward(
    prices: pd.DataFrame,
    strategy: str,
    grid: Mapping[str, Iterable] | None = None,
    objective: str = "sharpe",
    n_splits: int = 4,
    initial_train_frac: float = 0.4,
    **backtest_kwargs,
) -> dict:
    """Expanding-window walk-forward: re-tune before each out-of-sample block.

    Fold k trains on everything up to its test block and is evaluated only on
    that block; the blocks are then stitched into one continuous out-of-sample
    return stream, which is the honest picture of how the strategy would have
    performed if re-fit periodically in real time.
    """
    n = len(prices)
    start = int(n * initial_train_frac)
    if n_splits < 1 or start >= n:
        raise ValueError("n_splits and initial_train_frac leave no data to test on")
    bounds = np.linspace(start, n, n_splits + 1).astype(int)

    folds, oos_returns, oos_positions = [], [], []
    for k in range(n_splits):
        train = prices.iloc[: bounds[k]]
        test = prices.iloc[bounds[k] : bounds[k + 1]]
        if len(test) < 20:
            continue
        table = grid_search(train, strategy, grid, objective=objective, **backtest_kwargs)
        params = best_params(table, strategy, grid)
        result = bt.run(test, strategy, params, **backtest_kwargs)
        folds.append(
            {
                "fold": k + 1,
                "train_end": train.index[-1].date(),
                "test_start": test.index[0].date(),
                "test_end": test.index[-1].date(),
                **params,
                **{f"oos_{k2}": v for k2, v in result.stats.items()},
            }
        )
        oos_returns.append(result.returns)
        oos_positions.append(result.positions)

    if not folds:
        raise RuntimeError("no fold had enough test data; lower n_splits")

    stitched = pd.concat(oos_returns)
    positions = pd.concat(oos_positions)
    from . import metrics as m

    return {
        "folds": pd.DataFrame(folds),
        "oos_returns": stitched,
        "oos_stats": m.summarize(stitched, positions=positions),
    }


def sensitivity(table: pd.DataFrame, x: str, y: str, value: str = "sharpe") -> pd.DataFrame:
    """Pivot a grid-search table into an ``x`` by ``y`` surface of ``value``.

    A parameter set surrounded by good neighbours is robust; an isolated peak is
    usually curve fitting, and this is the quickest way to tell them apart.
    """
    return table.pivot_table(index=y, columns=x, values=value, aggfunc="mean")
