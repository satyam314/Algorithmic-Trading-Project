import numpy as np
import pandas as pd
import pytest

from trading import metrics as m


def test_total_return_compounds():
    r = pd.Series([0.10, -0.10, 0.05])
    assert m.total_return(r) == pytest.approx(1.10 * 0.90 * 1.05 - 1)


def test_cagr_of_doubling_over_one_year():
    r = pd.Series([2 ** (1 / 252) - 1] * 252)
    assert m.cagr(r) == pytest.approx(1.0, abs=1e-6)


def test_sharpe_matches_definition():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 2_000))
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert m.sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_drops_when_risk_free_rises():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0006, 0.01, 1_000))
    assert m.sharpe_ratio(r, risk_free=0.05) < m.sharpe_ratio(r, risk_free=0.0)


def test_zero_volatility_returns_zero_sharpe():
    assert m.sharpe_ratio(pd.Series([0.001] * 50)) == 0.0


def test_max_drawdown_known_path():
    # 100 -> 120 -> 60: peak-to-trough is -50%.
    r = pd.Series([0.20, -0.50])
    assert m.max_drawdown(r) == pytest.approx(-0.5)
    assert m.max_drawdown(pd.Series([0.01] * 20)) == pytest.approx(0.0)


def test_drawdown_duration_counts_underwater_bars():
    r = pd.Series([-0.10, 0.02, 0.02, 0.20, 0.01])
    assert m.max_drawdown_duration(r) == 3


def test_sortino_ignores_upside_volatility():
    upside_only = pd.Series([0.0, 0.05, 0.0, 0.05] * 20)
    mixed = pd.Series([-0.05, 0.05, -0.05, 0.05] * 20)
    assert m.sortino_ratio(upside_only) > m.sortino_ratio(mixed)


def test_turnover_and_trade_count():
    positions = pd.Series([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    assert m.trade_count(positions) == 2
    assert m.turnover(positions) == pytest.approx(4.0 * 252 / 6)
    assert m.exposure(positions) == pytest.approx(0.5)


def test_summarize_reports_every_headline_metric():
    r = pd.Series(np.random.default_rng(4).normal(0.0004, 0.01, 500))
    stats = m.summarize(r, positions=pd.Series(1.0, index=r.index))
    for key in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown", "trades"):
        assert key in stats and np.isfinite(stats[key])
