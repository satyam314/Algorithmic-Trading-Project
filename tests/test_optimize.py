import pytest

from trading import backtest as bt
from trading import optimize as opt


def test_combinations_covers_the_full_grid():
    grid = {"a": [1, 2, 3], "b": [10, 20]}
    combos = opt.combinations(grid)
    assert len(combos) == 6
    assert {"a": 2, "b": 20} in combos


def test_grid_search_is_sorted_by_objective(prices):
    table = opt.grid_search(prices, "smac", {"fast": [10, 20], "slow": [50, 100]})
    assert table["sharpe"].is_monotonic_decreasing
    assert set(table.columns) >= {"fast", "slow", "sharpe", "max_drawdown"}


def test_grid_search_minimizes_volatility_when_asked(prices):
    table = opt.grid_search(
        prices, "smac", {"fast": [10, 20], "slow": [50, 100]}, objective="volatility"
    )
    assert table["volatility"].is_monotonic_increasing


def test_grid_search_skips_invalid_combinations(prices):
    table = opt.grid_search(prices, "smac", {"fast": [10, 100], "slow": [50, 200]})
    assert (table["fast"] < table["slow"]).all()


def test_min_trades_filter_can_exhaust_the_grid(prices):
    with pytest.raises(RuntimeError):
        opt.grid_search(prices, "smac", {"fast": [10], "slow": [50]}, min_trades=10_000)


def test_optimize_and_validate_never_tunes_on_the_test_window(prices):
    grid = {"fast": [10, 20], "slow": [50, 100]}
    report = opt.optimize_and_validate(prices, "smac", grid, train_frac=0.7)
    assert report["train_period"][1] < report["test_period"][0]
    assert len(report["in_sample"].returns) + len(report["out_of_sample"].returns) == len(prices)
    # The reported in-sample run must be the grid winner it claims to be.
    top = report["search"].iloc[0]
    assert report["in_sample"].stats["sharpe"] == pytest.approx(top["sharpe"])


def test_walk_forward_stitches_disjoint_out_of_sample_blocks(prices):
    report = opt.walk_forward(
        prices, "smac", {"fast": [10, 20], "slow": [50, 100]}, n_splits=3
    )
    assert len(report["folds"]) == 3
    assert report["oos_returns"].index.is_monotonic_increasing
    assert not report["oos_returns"].index.duplicated().any()
    assert "sharpe" in report["oos_stats"]


def test_sensitivity_pivot_shape(prices):
    table = opt.grid_search(prices, "smac", {"fast": [10, 20], "slow": [50, 100, 150]})
    surface = opt.sensitivity(table, x="fast", y="slow")
    assert surface.shape == (3, 2)


def test_best_params_round_trip(prices):
    grid = {"fast": [10, 20], "slow": [50, 100]}
    table = opt.grid_search(prices, "smac", grid)
    params = opt.best_params(table, "smac", grid)
    assert set(params) == {"fast", "slow"}
    assert bt.run(prices, "smac", params).stats["sharpe"] == pytest.approx(table.iloc[0]["sharpe"])
