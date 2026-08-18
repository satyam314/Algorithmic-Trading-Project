"""Trading strategies.

A strategy maps OHLCV bars to a *target position* series in [-1, 1], where 1.0 is
fully long, 0.0 flat and -1.0 fully short. The position for bar t is decided from
information available at the close of bar t; the backtester applies it to the
return of bar t+1, so nothing here needs to shift its own output.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import indicators as ind

Strategy = Callable[..., pd.Series]


def _position(values, index: pd.Index, name: str) -> pd.Series:
    return pd.Series(values, index=index, name=name).fillna(0.0).clip(-1.0, 1.0)


def buy_and_hold(prices: pd.DataFrame) -> pd.Series:
    """Baseline: fully invested from the first bar."""
    return _position(1.0, prices.index, "buy_and_hold")


def momentum(
    prices: pd.DataFrame,
    lookback: int = 90,
    threshold: float = 0.0,
    allow_short: bool = False,
) -> pd.Series:
    """Time-series momentum: long while the trailing return clears ``threshold``.

    ``threshold`` is a fraction (0.02 = +2% over the lookback) and acts as a
    dead band that suppresses whipsaw around flat markets.
    """
    trailing = ind.roc(prices["close"], lookback)
    pos = np.where(trailing > threshold, 1.0, -1.0 if allow_short else 0.0)
    pos = pd.Series(pos, index=prices.index).where(trailing.notna())
    return _position(pos, prices.index, "momentum")


def smac(
    prices: pd.DataFrame,
    fast: int = 50,
    slow: int = 200,
    allow_short: bool = False,
) -> pd.Series:
    """Simple moving average crossover: long while fast SMA sits above slow SMA."""
    if fast >= slow:
        raise ValueError(f"fast window ({fast}) must be shorter than slow ({slow})")
    fast_ma = ind.sma(prices["close"], fast)
    slow_ma = ind.sma(prices["close"], slow)
    pos = np.where(fast_ma > slow_ma, 1.0, -1.0 if allow_short else 0.0)
    pos = pd.Series(pos, index=prices.index).where(slow_ma.notna())
    return _position(pos, prices.index, "smac")


def rsi_reversion(
    prices: pd.DataFrame,
    window: int = 14,
    entry: float = 30.0,
    exit: float = 55.0,
) -> pd.Series:
    """Mean reversion: buy oversold (RSI < entry), hold until RSI recovers past exit."""
    rsi = ind.rsi(prices["close"], window)
    state = 0.0
    out = np.zeros(len(prices))
    for i, value in enumerate(rsi.to_numpy()):
        if np.isnan(value):
            out[i] = 0.0
            continue
        if state == 0.0 and value < entry:
            state = 1.0
        elif state == 1.0 and value > exit:
            state = 0.0
        out[i] = state
    return _position(out, prices.index, "rsi_reversion")


def hybrid(
    prices: pd.DataFrame,
    fast: int = 50,
    slow: int = 200,
    rsi_window: int = 14,
    rsi_entry: float = 45.0,
    rsi_exit: float = 75.0,
    stop_atr: float = 3.0,
    vol_target: float | None = 0.20,
    max_leverage: float = 1.0,
) -> pd.Series:
    """SMAC trend filter + RSI entry timing, with an ATR stop and vol-scaled sizing.

    The crossover decides *whether* the regime is tradable; RSI decides *when* to
    engage inside it, which avoids buying the top of an extended move. Two
    enhancements sit on top of the raw signal:

    * ``stop_atr``  - exit if price closes more than N ATRs below the running high
      of the open trade (cuts the tail of a failed trend).
    * ``vol_target`` - scale the position by target / realized volatility, capped
      at ``max_leverage``, so risk contribution is steady across regimes.

    Set ``stop_atr=0`` or ``vol_target=None`` to switch either enhancement off.
    """
    if fast >= slow:
        raise ValueError(f"fast window ({fast}) must be shorter than slow ({slow})")

    close = prices["close"]
    fast_ma = ind.sma(close, fast)
    slow_ma = ind.sma(close, slow)
    rsi = ind.rsi(close, rsi_window)
    atr = ind.atr(prices["high"], prices["low"], close, rsi_window)

    uptrend = (fast_ma > slow_ma).to_numpy()
    ready = fast_ma.notna().to_numpy() & slow_ma.notna().to_numpy() & rsi.notna().to_numpy()
    rsi_v, close_v, atr_v = rsi.to_numpy(), close.to_numpy(), atr.to_numpy()

    raw = np.zeros(len(prices))
    in_trade = False
    peak = np.nan
    for i in range(len(prices)):
        if not ready[i]:
            continue
        if in_trade:
            peak = close_v[i] if np.isnan(peak) else max(peak, close_v[i])
            stopped = (
                stop_atr > 0
                and not np.isnan(atr_v[i])
                and close_v[i] < peak - stop_atr * atr_v[i]
            )
            if not uptrend[i] or rsi_v[i] > rsi_exit or stopped:
                in_trade, peak = False, np.nan
        elif uptrend[i] and rsi_v[i] < rsi_entry:
            in_trade, peak = True, close_v[i]
        raw[i] = 1.0 if in_trade else 0.0

    position = pd.Series(raw, index=prices.index)
    if vol_target:
        realized = ind.realized_vol(close.pct_change(), window=20)
        scale = (vol_target / realized).clip(upper=max_leverage).fillna(0.0)
        position = position * scale
    return _position(position, prices.index, "hybrid")


REGISTRY: dict[str, Strategy] = {
    "buy_and_hold": buy_and_hold,
    "momentum": momentum,
    "smac": smac,
    "rsi": rsi_reversion,
    "hybrid": hybrid,
}

#: Parameter grids used by ``optimize.grid_search`` and the ``optimize`` CLI command.
GRIDS: dict[str, dict[str, list]] = {
    "momentum": {
        "lookback": [20, 40, 60, 90, 120, 180, 250],
        "threshold": [0.0, 0.01, 0.02, 0.05],
    },
    "smac": {
        "fast": [10, 20, 30, 50, 80],
        "slow": [100, 150, 200, 250],
    },
    "rsi": {
        "window": [7, 10, 14, 21],
        "entry": [20.0, 25.0, 30.0, 35.0],
        "exit": [50.0, 55.0, 65.0, 70.0],
    },
    "hybrid": {
        "fast": [20, 30, 50],
        "slow": [100, 150, 200],
        "rsi_window": [10, 14, 21],
        "rsi_entry": [40.0, 45.0, 55.0],
        "rsi_exit": [70.0, 75.0, 80.0],
        "stop_atr": [0.0, 3.0],
    },
}


def build(name: str, **params) -> Callable[[pd.DataFrame], pd.Series]:
    """Return a zero-argument-parameterized strategy callable by registry name."""
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; choose from {sorted(REGISTRY)}")
    func = REGISTRY[name]
    return lambda prices: func(prices, **params)
