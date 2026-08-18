import numpy as np
import pandas as pd
import pytest

from trading import indicators as ind


def test_sma_matches_manual_average():
    s = pd.Series([1.0, 2, 3, 4, 5])
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[4] == pytest.approx(4.0)


def test_indicators_are_causal():
    """Appending a future bar must not change any already-computed value."""
    s = pd.Series(np.linspace(10, 20, 60) + np.sin(np.arange(60)))
    for fn in (lambda x: ind.sma(x, 10), lambda x: ind.ema(x, 10), lambda x: ind.rsi(x, 14)):
        base = fn(s)
        extended = fn(pd.concat([s, pd.Series([99.0])], ignore_index=True))
        pd.testing.assert_series_equal(base, extended.iloc[: len(s)], check_names=False)


def test_rsi_bounds_and_extremes():
    rising = pd.Series(np.arange(1, 60, dtype=float))
    falling = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert ind.rsi(rising, 14).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi(falling, 14).iloc[-1] == pytest.approx(0.0)

    noisy = pd.Series(np.abs(np.random.default_rng(0).normal(100, 5, 300)))
    values = ind.rsi(noisy, 14).dropna()
    assert values.between(0, 100).all()
    assert len(values) == len(noisy) - 14  # warm-up bars stay NaN


def test_atr_is_positive_and_tracks_range(prices):
    atr = ind.atr(prices["high"], prices["low"], prices["close"], 14).dropna()
    assert (atr > 0).all()
    assert atr.max() < (prices["high"] - prices["low"]).max() * 5


def test_crossover_flags_direction():
    fast = pd.Series([1.0, 1, 3, 3, 1])
    slow = pd.Series([2.0, 2, 2, 2, 2])
    signal = ind.crossover(fast, slow)
    assert signal.iloc[2] == 1.0  # crossed above
    assert signal.iloc[4] == -1.0  # crossed below
    assert signal.iloc[1] == 0.0


def test_realized_vol_scales_with_noise():
    rng = np.random.default_rng(3)
    quiet = pd.Series(rng.normal(0, 0.005, 500))
    wild = pd.Series(rng.normal(0, 0.02, 500))
    assert ind.realized_vol(wild).mean() > 3 * ind.realized_vol(quiet).mean()
