import numpy as np
import pandas as pd
import pytest

from trading import backtest as bt
from trading import metrics as m
from trading import strategies as st


def test_buy_and_hold_tracks_the_market(prices):
    result = bt.run(prices, "buy_and_hold", cost_bps=0, slippage_bps=0)
    market = prices["close"].iloc[-1] / prices["close"].iloc[0] - 1
    assert m.total_return(result.returns) == pytest.approx(market, rel=1e-9)


def test_positions_are_lagged_so_there_is_no_lookahead(prices):
    signal = st.smac(prices, fast=20, slow=100)
    result = bt.run(prices, "smac", {"fast": 20, "slow": 100})
    pd.testing.assert_series_equal(
        result.positions, signal.shift(1).fillna(0.0), check_names=False
    )


def test_future_bars_cannot_change_past_pnl(prices):
    """Truncating history must leave the overlapping part of the P&L identical."""
    full = bt.run(prices, "hybrid")
    partial = bt.run(prices.iloc[:-200], "hybrid")
    overlap = partial.returns.index
    pd.testing.assert_series_equal(
        full.returns.loc[overlap], partial.returns, check_names=False
    )


def test_costs_reduce_returns_and_scale_with_turnover(prices):
    free = bt.run(prices, "smac", {"fast": 10, "slow": 50}, cost_bps=0, slippage_bps=0)
    charged = bt.run(prices, "smac", {"fast": 10, "slow": 50}, cost_bps=10, slippage_bps=5)
    assert charged.costs.sum() > 0
    assert m.total_return(charged.returns) < m.total_return(free.returns)
    assert charged.costs.sum() == pytest.approx(
        free.positions.diff().abs().fillna(free.positions.abs()).sum() * 15 / 10_000
    )


def test_flat_strategy_earns_nothing(prices):
    result = bt.run(prices, lambda p: pd.Series(0.0, index=p.index))
    assert result.returns.abs().sum() == pytest.approx(0.0)


def test_every_registered_strategy_produces_valid_positions(prices):
    for name in st.REGISTRY:
        result = bt.run(prices, name)
        assert result.positions.between(-1, 1).all()
        assert not result.positions.isna().any()
        assert len(result.returns) == len(prices)
        assert np.isfinite(result.stats["sharpe"])


def test_hybrid_stop_and_vol_target_cut_risk(prices):
    plain = bt.run(prices, "hybrid", {"stop_atr": 0.0, "vol_target": None})
    guarded = bt.run(prices, "hybrid", {"stop_atr": 2.0, "vol_target": 0.15})
    assert guarded.stats["volatility"] < plain.stats["volatility"]
    assert guarded.stats["max_drawdown"] >= plain.stats["max_drawdown"]


def test_smac_rejects_inverted_windows(prices):
    with pytest.raises(ValueError):
        bt.run(prices, "smac", {"fast": 200, "slow": 50})


def test_summary_and_uplift_tables(prices):
    results = bt.run_many(prices, {"buy_and_hold": {}, "smac": {"fast": 20, "slow": 100}})
    table = bt.summary_table(results)
    assert set(table.index) == {"buy_and_hold", "smac"}
    uplift = bt.relative_to_baseline(results)
    assert list(uplift.index) == ["smac"]
    assert uplift.loc["smac", "sharpe_delta"] == pytest.approx(
        results["smac"].stats["sharpe"] - results["buy_and_hold"].stats["sharpe"]
    )


def test_split_is_chronological(prices):
    train, test = bt.split(prices, 0.7)
    assert len(train) + len(test) == len(prices)
    assert train.index[-1] < test.index[0]
