# MSFT trading strategy backtester

Momentum, SMA-crossover (SMAC), RSI and hybrid (SMAC + RSI) strategies backtested on
**2,768 trading days of Microsoft daily data (2013-01-02 → 2023-12-29)**, with transaction
costs, parameter optimization, out-of-sample validation and walk-forward re-fitting.

Everything reported here is produced by the code in this repo — `scripts/generate_report.py`
regenerates [`results/REPORT.md`](results/REPORT.md) end to end.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
PYTHONPATH=src .venv/bin/python -m trading compare
```

Other commands (all accept `--ticker`, `--start`, `--end`, `--cost-bps`, `--slippage-bps`,
`--risk-free`, `--outdir`, and `--offline` for a no-network synthetic series):

```bash
PYTHONPATH=src .venv/bin/python -m trading run --strategy hybrid --set fast=50 --set slow=150
```

```bash
PYTHONPATH=src .venv/bin/python -m trading optimize --strategy smac --objective sharpe --heatmap fast,slow
```

```bash
PYTHONPATH=src .venv/bin/python -m trading walkforward --strategy hybrid --splits 4
```

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_report.py --ticker MSFT
```

Prices come from Yahoo Finance and are cached as CSV under `data/`; reruns are offline and
deterministic. If the download fails, a synthetic GBM series keeps every command runnable.

## Strategies

| name | rule | key parameters |
| --- | --- | --- |
| `buy_and_hold` | always fully invested — the baseline | — |
| `momentum` | long while the trailing return over `lookback` clears `threshold` | `lookback`, `threshold` |
| `smac` | long while the fast SMA is above the slow SMA | `fast`, `slow` |
| `rsi` | buy oversold (RSI < `entry`), exit once RSI recovers past `exit` | `window`, `entry`, `exit` |
| `hybrid` | SMAC decides *whether* the regime is tradable, RSI decides *when* to enter | all of the above |

The hybrid strategy carries the two enhancements that separate it from a naive crossover:

- **ATR trailing stop** (`stop_atr`): exit when price closes more than N average true ranges
  below the running high of the open trade, which truncates failed trends.
- **Volatility targeting** (`vol_target`): scale position size by target / realized volatility
  (capped at `max_leverage`), so risk contribution stays steady across calm and turbulent regimes.

Both cut risk as intended — on the full sample the hybrid runs at **15.0% volatility and a
-20.1% max drawdown** versus **26.9% / -37.1%** for buy-and-hold.

## Methodology

- **No look-ahead.** A strategy sees bar *t* only at its close, so its target position is
  applied to the return of bar *t+1*. `backtest.run` shifts positions one bar; a test asserts
  that appending future bars cannot change past P&L.
- **Costs.** 5 bps commission + 2 bps slippage charged on every unit of position change, so a
  0 → 1 entry costs 7 bps. Turnover-hungry parameter sets pay for themselves or lose.
- **In-sample / out-of-sample.** Parameters are searched on the first 70% of history
  (through 2020-09-10) and reported on the untouched remainder.
- **Walk-forward.** Expanding-window re-fitting before each of four out-of-sample blocks,
  stitched into one continuous return stream — the honest picture of periodic re-tuning.
- **Robustness over peaks.** `optimize.sensitivity` pivots the grid into a Sharpe surface;
  a parameter set surrounded by good neighbours beats an isolated spike.

## Results

Untuned strategies, full sample, net of costs:

| strategy | total return | CAGR | volatility | Sharpe | max drawdown | Calmar | exposure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| buy_and_hold | 1564.6% | 29.2% | 26.9% | 1.09 | -37.1% | 0.79 | 100% |
| smac | 949.0% | 23.9% | 23.3% | 1.04 | -28.0% | 0.85 | 80% |
| hybrid | 310.2% | 13.7% | 15.0% | 0.93 | -20.1% | 0.68 | 43% |
| momentum | 382.6% | 15.4% | 22.5% | 0.75 | -40.5% | 0.38 | 80% |
| rsi | 52.9% | 3.9% | 8.4% | 0.50 | -15.5% | 0.26 | 8% |

Tuning uplift on the **held-out** window (2020-09-11 → 2023-12-29), tuned parameters versus
untuned defaults:

| strategy | default return | tuned return | uplift | default Sharpe | tuned Sharpe |
| --- | --- | --- | --- | --- | --- |
| smac | 52.9% | 60.8% | **+15.0%** | 0.88 | 0.94 |
| momentum | 56.2% | 42.1% | -25.1% | 0.83 | 0.71 |
| hybrid | 29.9% | 24.5% | -18.1% | 0.75 | 0.71 |
| rsi | 1.6% | -2.1% | — | 0.10 | 0.07 |

Two things worth stating plainly, because they are the actual findings:

1. **Optimization transfers for the trend family and not for the rest.** Tuned SMAC carried a
   ~15% return improvement and +0.06 Sharpe into data the search never saw. Momentum, RSI and
   hybrid all looked better in-sample and gave the gains back out-of-sample — a textbook
   overfitting signature, which is exactly what the held-out split exists to expose. In-sample
   the tuned hybrid reaches Sharpe 1.48 versus 0.71 out-of-sample; reporting the former as a
   result would be the mistake.
2. **No long-only rule beat buy-and-hold on raw return over 2013–2023,** and none should be
   expected to: MSFT compounded at 29% a year with a single -37% drawdown. What the signals buy
   you is risk, not return — the hybrid delivers roughly half the volatility and a 17-point
   shallower drawdown while invested only 43% of the time, and SMAC posts the best Calmar (0.85
   vs 0.79) of the study. That is the trade-off the risk metrics are there to quantify.

Walk-forward hybrid (re-fit four times): 9.0% CAGR, 11.0% volatility, Sharpe 0.84,
-12.4% max drawdown, 19% average exposure.

## Metrics

`metrics.py` implements total return, CAGR, annualized volatility, Sharpe, Sortino, drawdown
series, max drawdown and its duration, Calmar, hit rate, exposure, turnover and trade count.
Sharpe and Sortino accept an annual risk-free rate (`--risk-free 0.04`).

## Layout

```
src/trading/
  data.py         Yahoo Finance download, CSV cache, synthetic fallback
  indicators.py   SMA, EMA, ROC, Wilder RSI, ATR, realized vol, crossover
  strategies.py   strategy registry + parameter grids
  backtest.py     position lagging, costs, equity curve, summary tables
  metrics.py      risk and performance metrics
  optimize.py     grid search, IS/OOS split, walk-forward, sensitivity surfaces
  plots.py        equity curves, drawdowns, signal overlays, parameter heatmaps
  cli.py          run / compare / optimize / walkforward
scripts/generate_report.py   full study -> results/REPORT.md
tests/                       35 tests: indicators, metrics, backtest, optimizer
```

## Tests

```bash
.venv/bin/python -m pytest
```

35 tests run on a deterministic synthetic series, so they need no network. They cover indicator
causality, RSI bounds, known-value drawdown and Sharpe cases, cost accounting, the no-look-ahead
property, grid-search ordering and the guarantee that tuning never touches the test window.

## Limitations

Daily closes only, long/flat, one ticker, fixed cost model, no dividends beyond Yahoo's adjusted
prices, no borrow costs or short constraints, and no slippage model that scales with size. This
is a research harness, not a trading system — nothing here is investment advice.
