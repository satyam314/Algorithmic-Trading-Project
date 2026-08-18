"""Command line entry point: ``python -m trading <command>``.

Commands
--------
run          backtest a single strategy and write its charts
compare      backtest every strategy against buy-and-hold and tabulate the uplift
optimize     grid-search one strategy in-sample, validate out-of-sample
walkforward  expanding-window re-fitting, stitched out-of-sample performance
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import backtest as bt
from . import data as dataset
from . import metrics as m
from . import optimize as opt
from . import plots
from . import strategies as st

RESULTS = dataset.PROJECT_ROOT / "results"

#: Defaults used by ``compare``; the tuned values come from ``optimize``.
DEFAULT_SPECS: dict[str, dict] = {
    "buy_and_hold": {},
    "momentum": {"lookback": 90, "threshold": 0.0},
    "smac": {"fast": 50, "slow": 200},
    "rsi": {"window": 14, "entry": 30.0, "exit": 55.0},
    "hybrid": {"fast": 50, "slow": 200, "rsi_window": 14, "rsi_entry": 45.0, "rsi_exit": 75.0},
}


def _parse_params(pairs: list[str] | None) -> dict:
    """Turn ``["fast=20", "rsi_entry=45"]`` into typed kwargs."""
    params: dict[str, object] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        try:
            value: object = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        params[key.strip()] = value
    return params


def _load(args) -> pd.DataFrame:
    prices = dataset.load_prices(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        offline=args.offline,
    )
    span = f"{prices.index[0].date()} -> {prices.index[-1].date()}"
    print(f"{args.ticker}: {len(prices):,} trading days ({span})\n")
    return prices


def _bt_kwargs(args) -> dict:
    return {
        "cost_bps": args.cost_bps,
        "slippage_bps": args.slippage_bps,
        "risk_free": args.risk_free,
    }


def _outdir(args) -> Path:
    path = Path(args.outdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_run(args) -> None:
    prices = _load(args)
    params = DEFAULT_SPECS.get(args.strategy, {}) | _parse_params(args.set)
    result = bt.run(prices, args.strategy, params, **_bt_kwargs(args))
    out = _outdir(args)

    print(result.label)
    print(m.format_table(pd.DataFrame([result.stats], index=[args.strategy])).T.to_string())

    result.to_frame().to_csv(out / f"{args.strategy}_daily.csv")
    plots.equity_curves({result.label: result}, out / f"{args.strategy}_equity.png")
    plots.signal_overlay(
        prices,
        result,
        out / f"{args.strategy}_signals.png",
        fast=params.get("fast", 50),
        slow=params.get("slow", 200),
    )
    plots.monthly_returns(result, out / f"{args.strategy}_monthly.png")
    print(f"\nwrote charts and daily log to {out}")


def cmd_compare(args) -> None:
    prices = _load(args)
    specs = dict(DEFAULT_SPECS)
    if args.params_file:
        specs |= json.loads(Path(args.params_file).read_text())
    results = bt.run_many(prices, specs, **_bt_kwargs(args))
    out = _outdir(args)

    table = bt.summary_table(results)
    print("Performance (net of costs)")
    print(m.format_table(table).to_string(), "\n")

    uplift = bt.relative_to_baseline(results, baseline=args.baseline)
    print(f"Versus {args.baseline}")
    print(uplift.round(2).to_string())

    table.to_csv(out / "summary.csv")
    uplift.to_csv(out / "uplift_vs_baseline.csv")
    plots.equity_curves(results, out / "equity_curves.png")
    plots.drawdowns(results, out / "drawdowns.png")
    print(f"\nwrote tables and charts to {out}")


def cmd_optimize(args) -> None:
    prices = _load(args)
    report = opt.optimize_and_validate(
        prices,
        args.strategy,
        objective=args.objective,
        train_frac=args.train_frac,
        **_bt_kwargs(args),
    )
    out = _outdir(args)

    print(f"searched {len(report['search']):,} valid parameter sets on "
          f"{report['train_period'][0].date()} -> {report['train_period'][1].date()}")
    print(f"\nTop {args.top} in-sample by {args.objective}:")
    print(report["search"].head(args.top).round(3).to_string(index=False))
    print(f"\nselected: {report['params']}")

    comparison = pd.DataFrame(
        {
            "in_sample": report["in_sample"].stats,
            "out_of_sample": report["out_of_sample"].stats,
        }
    ).T
    print(f"\nHeld-out period {report['test_period'][0].date()} -> "
          f"{report['test_period'][1].date()}")
    print(m.format_table(comparison).to_string())

    report["search"].to_csv(out / f"{args.strategy}_grid.csv", index=False)
    (out / f"{args.strategy}_best_params.json").write_text(
        json.dumps({args.strategy: report["params"]}, indent=2, default=str)
    )
    if args.heatmap:
        x, y = args.heatmap.split(",")
        pivot = opt.sensitivity(report["search"], x=x.strip(), y=y.strip(), value=args.objective)
        plots.parameter_surface(
            pivot, out / f"{args.strategy}_surface.png", f"{args.objective} by {x} / {y}"
        )
    print(f"\nwrote grid and best params to {out}")


def cmd_walkforward(args) -> None:
    prices = _load(args)
    report = opt.walk_forward(
        prices,
        args.strategy,
        objective=args.objective,
        n_splits=args.splits,
        **_bt_kwargs(args),
    )
    out = _outdir(args)

    print("Fold-by-fold (parameters re-fit before each block)")
    print(report["folds"].round(3).to_string(index=False), "\n")
    print("Stitched out-of-sample")
    print(m.format_table(pd.DataFrame([report["oos_stats"]], index=["walk_forward"])).T.to_string())

    report["folds"].to_csv(out / f"{args.strategy}_walkforward.csv", index=False)
    print(f"\nwrote fold table to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trading", description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--refresh", action="store_true", help="ignore the CSV cache")
    parser.add_argument("--offline", action="store_true", help="use synthetic prices, no network")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="commission per unit traded")
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--risk-free", type=float, default=0.0, help="annual rate, 0.04 = 4%%")
    parser.add_argument("--outdir", default=str(RESULTS))
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="backtest a single strategy")
    run.add_argument("--strategy", default="hybrid", choices=sorted(st.REGISTRY))
    run.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a parameter")
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser("compare", help="all strategies against the baseline")
    compare.add_argument("--baseline", default="buy_and_hold", choices=sorted(st.REGISTRY))
    compare.add_argument("--params-file", help="JSON of {strategy: params} overrides")
    compare.set_defaults(func=cmd_compare)

    optimize = sub.add_parser("optimize", help="grid search with an out-of-sample check")
    optimize.add_argument("--strategy", default="hybrid", choices=sorted(st.GRIDS))
    optimize.add_argument("--objective", default="sharpe")
    optimize.add_argument("--train-frac", type=float, default=0.7)
    optimize.add_argument("--top", type=int, default=10)
    optimize.add_argument("--heatmap", metavar="X,Y", help="parameters to plot, e.g. fast,slow")
    optimize.set_defaults(func=cmd_optimize)

    walk = sub.add_parser("walkforward", help="expanding-window re-fitting")
    walk.add_argument("--strategy", default="hybrid", choices=sorted(st.GRIDS))
    walk.add_argument("--objective", default="sharpe")
    walk.add_argument("--splits", type=int, default=4)
    walk.set_defaults(func=cmd_walkforward)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    pd.set_option("display.width", 160, "display.max_columns", 40)
    args.func(args)


if __name__ == "__main__":
    main()
