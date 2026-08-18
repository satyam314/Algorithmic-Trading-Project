"""Matplotlib charts: equity curves, drawdowns, signal overlays, parameter surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402

from . import indicators as ind  # noqa: E402
from . import metrics as m  # noqa: E402

STYLE = {"figure.figsize": (11, 6), "axes.grid": True, "grid.alpha": 0.3, "font.size": 10}


def _save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def equity_curves(results: Mapping[str, object], path: Path | str, log_scale: bool = True) -> Path:
    """Growth of $1 for each strategy on one axis."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        for name, res in results.items():
            curve = m.equity_curve(res.returns)
            ax.plot(curve.index, curve.to_numpy(), label=f"{name} (x{curve.iloc[-1]:.2f})", lw=1.4)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title("Growth of $1, net of costs")
        ax.set_ylabel("multiple of initial capital")
        ax.legend(loc="upper left", frameon=False)
        return _save(fig, path)


def drawdowns(results: Mapping[str, object], path: Path | str) -> Path:
    """Underwater plot — how deep and how long each strategy stayed below its peak."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        for name, res in results.items():
            dd = m.drawdown(res.returns) * 100
            ax.plot(dd.index, dd.to_numpy(), label=f"{name} (min {dd.min():.1f}%)", lw=1.2)
        ax.set_title("Drawdown from running peak")
        ax.set_ylabel("drawdown (%)")
        ax.legend(loc="lower left", frameon=False)
        return _save(fig, path)


def signal_overlay(prices, result, path: Path | str, fast: int = 50, slow: int = 200) -> Path:
    """Price with moving averages and RSI, shaded where the strategy is invested."""
    close = prices["close"]
    with plt.rc_context(STYLE):
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(11, 7), height_ratios=[3, 1]
        )
        top.plot(close.index, close.to_numpy(), lw=1.0, label="close", color="0.25")
        top.plot(close.index, ind.sma(close, fast).to_numpy(), lw=1.0, label=f"SMA {fast}")
        top.plot(close.index, ind.sma(close, slow).to_numpy(), lw=1.0, label=f"SMA {slow}")
        top.fill_between(
            close.index,
            0,
            1,
            where=(result.positions.abs() > 1e-9).to_numpy(),
            transform=top.get_xaxis_transform(),
            alpha=0.12,
            color="tab:green",
            label="in position",
        )
        top.set_title(f"{result.label} — signal overlay")
        top.set_ylabel("price")
        top.legend(loc="upper left", frameon=False, ncols=2)

        rsi = ind.rsi(close, 14)
        bottom.plot(rsi.index, rsi.to_numpy(), lw=1.0, color="tab:purple")
        bottom.axhline(70, ls="--", lw=0.8, color="0.5")
        bottom.axhline(30, ls="--", lw=0.8, color="0.5")
        bottom.set_ylabel("RSI(14)")
        return _save(fig, path)


def parameter_surface(pivot, path: Path | str, title: str = "Sharpe by parameter pair") -> Path:
    """Heatmap of an optimization surface; flat neighbourhoods beat isolated peaks."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(pivot.to_numpy(), cmap="RdYlGn", aspect="auto", origin="lower")
        ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
        ax.set_xlabel(pivot.columns.name)
        ax.set_ylabel(pivot.index.name)
        ax.set_title(title)
        ax.grid(False)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.to_numpy()[i, j]
                if value == value:  # skip NaN
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, label="Sharpe")
        return _save(fig, path)


def monthly_returns(result, path: Path | str) -> Path:
    """Bar chart of monthly net returns — where the equity curve came from."""
    monthly = result.returns.resample("ME").apply(lambda r: (1 + r).prod() - 1) * 100
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        colors = ["tab:green" if v >= 0 else "tab:red" for v in monthly]
        ax.bar(monthly.index, monthly.to_numpy(), width=20, color=colors)
        ax.set_title(f"{result.label} — monthly net returns")
        ax.set_ylabel("return (%)")
        return _save(fig, path)
