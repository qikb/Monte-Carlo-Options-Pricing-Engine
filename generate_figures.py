"""
Figure generation for the Monte Carlo Options Pricing Engine.
=============================================================

Runs the engine on a single market snapshot and saves a set of explanatory
charts into ./images. These are the figures discussed in the README.

Usage
-----
    python generate_figures.py AAPL --strike 280 --days 90
    python generate_figures.py --offline               # no network needed

Each figure is intentionally annotated so a reader can interpret it without
re-deriving the maths.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend so it runs on a server
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from monte_carlo_engine import (
    BlackScholes,
    MarketData,
    MonteCarloEngine,
    OptionContract,
    fetch_market_data,
    _synthetic,
)

# ---------------------------------------------------------------------------
# House style
# ---------------------------------------------------------------------------
INK = "#1b2a4a"      # dark navy for text / spines
ACCENT = "#2f6df0"   # primary blue
ACCENT2 = "#e8762b"  # orange
GOOD = "#1f9d6b"     # green
BAD = "#d1495b"      # red
GREY = "#9aa6b2"
BG = "#ffffff"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.color": "#e7ebf0",
    "grid.linewidth": 1.0,
    "legend.frameon": False,
    "figure.dpi": 130,
})

IMAGES_DIR = "images"
_dollar = FuncFormatter(lambda x, _: f"${x:,.0f}")


def _save(fig: plt.Figure, name: str) -> None:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 1 - simulated price paths (fan chart)
# ---------------------------------------------------------------------------
def fig_price_paths(engine: MonteCarloEngine, contract: OptionContract, market: MarketData) -> None:
    n_steps = max(2, int(round(contract.maturity * 365)))
    sample_paths = engine.simulate_paths(250, n_steps, contract.maturity, rng=np.random.default_rng(1))
    band_paths = engine.simulate_paths(20_000, n_steps, contract.maturity, rng=np.random.default_rng(2))
    days = np.arange(n_steps + 1)

    p05, p50, p95 = np.percentile(band_paths, [5, 50, 95], axis=0)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(days, sample_paths.T, color=ACCENT, alpha=0.05, linewidth=0.8)
    ax.fill_between(days, p05, p95, color=ACCENT, alpha=0.18,
                    label="5th-95th percentile (20k paths)")
    ax.plot(days, p50, color=INK, linewidth=2.2, label="median path")
    ax.axhline(contract.strike, color=ACCENT2, linestyle="--", linewidth=1.8,
               label=f"strike  ${contract.strike:,.0f}")
    ax.scatter([0], [market.spot], color=BAD, zorder=5, s=45,
               label=f"spot  ${market.spot:,.0f}")

    ax.set_title(f"{market.ticker}: 250 sample price paths to expiry ({n_steps} days)")
    ax.set_xlabel("days to expiry")
    ax.set_ylabel("simulated price")
    ax.yaxis.set_major_formatter(_dollar)
    ax.set_xlim(0, n_steps)
    ax.legend(loc="upper left")
    _save(fig, "price_paths.png")


# ---------------------------------------------------------------------------
# Figure 2 - terminal price distribution
# ---------------------------------------------------------------------------
def fig_terminal_distribution(engine: MonteCarloEngine, contract: OptionContract, market: MarketData) -> None:
    s_t = engine.simulate_terminal(200_000, contract.maturity, rng=np.random.default_rng(3))
    k = contract.strike
    prob_itm = float(np.mean(s_t > k)) if contract.option_type == "call" else float(np.mean(s_t < k))

    fig, ax = plt.subplots(figsize=(9, 5.2))
    counts, bins, patches = ax.hist(s_t, bins=120, color=ACCENT, alpha=0.85, edgecolor="white", linewidth=0.2)

    # shade the in-the-money region
    itm = bins[:-1] >= k if contract.option_type == "call" else bins[:-1] <= k
    for in_money, patch in zip(itm, patches):
        if in_money:
            patch.set_facecolor(GOOD)

    ax.axvline(k, color=ACCENT2, linestyle="--", linewidth=1.8, label=f"strike  ${k:,.0f}")
    ax.axvline(market.spot, color=BAD, linestyle=":", linewidth=1.8, label=f"spot  ${market.spot:,.0f}")
    ax.axvline(s_t.mean(), color=INK, linewidth=1.6, label=f"E[S_T]  ${s_t.mean():,.0f}")

    ax.set_title(f"{market.ticker}: distribution of simulated prices at expiry")
    ax.set_xlabel("terminal price  S_T")
    ax.set_ylabel("number of simulated paths")
    ax.xaxis.set_major_formatter(_dollar)
    ax.text(0.98, 0.95,
            f"P(finishes in-the-money) = {prob_itm * 100:.1f}%\n"
            f"green area = pays off",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GREY))
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80))
    _save(fig, "terminal_distribution.png")


# ---------------------------------------------------------------------------
# Figure 3 - Monte Carlo convergence
# ---------------------------------------------------------------------------
def fig_convergence(engine: MonteCarloEngine, contract: OptionContract, market: MarketData) -> None:
    bs_price = BlackScholes(market.spot, contract.strike, market.rate, market.sigma,
                            contract.maturity).price(contract.option_type)
    std = engine.convergence(contract, max_paths=200_000, method="standard")
    ctrl = engine.convergence(contract, max_paths=200_000, method="control")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    for data, color, label in ((std, ACCENT, "standard MC"), (ctrl, GOOD, "control-variate MC")):
        band = 1.96 * data["std_error"]
        ax.fill_between(data["n"], data["price"] - band, data["price"] + band,
                        color=color, alpha=0.20, label=f"{label} 95% band")
        ax.plot(data["n"], data["price"], color=color, linewidth=1.8)

    ax.axhline(bs_price, color=INK, linewidth=2.0, linestyle="--",
               label=f"Black-Scholes  ${bs_price:.3f}")
    ax.set_xscale("log")
    ax.set_title(f"{market.ticker}: Monte Carlo estimate converging to Black-Scholes")
    ax.set_xlabel("number of simulated paths (log scale)")
    ax.set_ylabel(f"{contract.option_type} price estimate")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:.2f}"))
    ax.legend(loc="upper right")
    _save(fig, "convergence.png")


# ---------------------------------------------------------------------------
# Figure 4 - payoff / profit diagram at expiry
# ---------------------------------------------------------------------------
def fig_payoff(engine: MonteCarloEngine, contract: OptionContract, market: MarketData) -> None:
    k = contract.strike
    grid = np.linspace(0.4 * k, 1.6 * k, 400)
    call_prem = engine.price_european(OptionContract(k, contract.maturity, "call"), method="control").price
    put_prem = engine.price_european(OptionContract(k, contract.maturity, "put"), method="control").price

    call_payoff = np.maximum(grid - k, 0)
    put_payoff = np.maximum(k - grid, 0)
    call_pnl = call_payoff - call_prem
    put_pnl = put_payoff - put_prem

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    for ax, payoff, pnl, prem, name, be in (
        (axes[0], call_payoff, call_pnl, call_prem, "Long call", k + call_prem),
        (axes[1], put_payoff, put_pnl, put_prem, "Long put", k - put_prem),
    ):
        ax.axhline(0, color=GREY, linewidth=1.0)
        ax.plot(grid, payoff, color=ACCENT, linewidth=2.0, label="payoff at expiry")
        ax.plot(grid, pnl, color=GOOD, linewidth=2.0, label="profit (payoff - premium)")
        ax.fill_between(grid, pnl, 0, where=pnl >= 0, color=GOOD, alpha=0.12)
        ax.fill_between(grid, pnl, 0, where=pnl < 0, color=BAD, alpha=0.12)
        ax.axvline(k, color=ACCENT2, linestyle="--", linewidth=1.4, label=f"strike ${k:,.0f}")
        ax.axvline(be, color=INK, linestyle=":", linewidth=1.4, label=f"breakeven ${be:,.0f}")
        ax.set_title(f"{name}  (premium ${prem:.2f})")
        ax.set_xlabel("price at expiry")
        ax.xaxis.set_major_formatter(_dollar)
        ax.legend(loc="upper center", fontsize=8.5)
    axes[0].set_ylabel("$ per share")
    fig.suptitle(f"{market.ticker}: option payoff and profit at expiry", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "payoff_diagram.png")


# ---------------------------------------------------------------------------
# Figure 5 - variance reduction comparison
# ---------------------------------------------------------------------------
def fig_variance_reduction(engine: MonteCarloEngine, contract: OptionContract, market: MarketData) -> None:
    methods = ["standard", "antithetic", "control"]
    labels = ["Standard", "Antithetic", "Control variate"]
    results = [engine.price_european(contract, n_paths=100_000, method=m) for m in methods]
    se = np.array([r.std_error for r in results])
    speedup = (se[0] / se) ** 2  # paths needed for the same accuracy

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = [GREY, ACCENT, GOOD]
    bars = ax1.bar(labels, se, color=colors, edgecolor="white")
    ax1.set_title("Standard error at 100k paths")
    ax1.set_ylabel("standard error of the price ($)")
    for bar, val in zip(bars, se):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.4f}",
                 ha="center", va="bottom", fontsize=10)

    bars2 = ax2.bar(labels, speedup, color=colors, edgecolor="white")
    ax2.set_title("Efficiency vs standard MC")
    ax2.set_ylabel("equivalent simulation speed-up (x)")
    for bar, val in zip(bars2, speedup):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}x",
                 ha="center", va="bottom", fontsize=10)

    fig.suptitle(f"{market.ticker}: variance reduction shrinks the error for free",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "variance_reduction.png")


# ---------------------------------------------------------------------------
# Figure 6 - Greeks profiles vs spot
# ---------------------------------------------------------------------------
def fig_greeks(contract: OptionContract, market: MarketData) -> None:
    spots = np.linspace(0.6 * contract.strike, 1.4 * contract.strike, 200)
    deltas, gammas, vegas = [], [], []
    for s in spots:
        bs = BlackScholes(s, contract.strike, market.rate, market.sigma, contract.maturity)
        deltas.append(bs.delta(contract.option_type))
        gammas.append(bs.gamma())
        vegas.append(bs.vega())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = (
        (axes[0], deltas, "Delta", "sensitivity to $1 move", ACCENT),
        (axes[1], gammas, "Gamma", "change in Delta per $1 move", ACCENT2),
        (axes[2], vegas, "Vega", "value per 1% vol change", GOOD),
    )
    for ax, series, title, ylab, color in panels:
        ax.plot(spots, series, color=color, linewidth=2.2)
        ax.axvline(contract.strike, color=GREY, linestyle="--", linewidth=1.2, label="strike")
        ax.axvline(market.spot, color=BAD, linestyle=":", linewidth=1.4, label="current spot")
        ax.set_title(title)
        ax.set_xlabel("spot price")
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_formatter(_dollar)
        ax.legend(fontsize=8.5)
    fig.suptitle(f"{market.ticker}: {contract.option_type} Greeks across spot prices "
                 f"(K=${contract.strike:,.0f}, T={contract.maturity*365:.0f}d)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "greeks_profile.png")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate README figures for the MC engine.")
    p.add_argument("ticker", nargs="?", default="AAPL")
    p.add_argument("--strike", type=float, default=None)
    p.add_argument("--days", type=float, default=90)
    p.add_argument("--type", choices=["call", "put"], default="call")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args(argv)

    market = _synthetic(args.ticker) if args.offline else fetch_market_data(args.ticker)
    strike = args.strike if args.strike is not None else round(market.spot)
    contract = OptionContract(strike, args.days / 365.0, args.type)
    engine = MonteCarloEngine(market, seed=42)

    print(f"Generating figures for {market.ticker}  spot=${market.spot}  "
          f"K=${strike}  T={args.days:.0f}d  sigma={market.sigma:.4f}  r={market.rate:.4f}")
    fig_price_paths(engine, contract, market)
    fig_terminal_distribution(engine, contract, market)
    fig_convergence(engine, contract, market)
    fig_payoff(engine, contract, market)
    fig_variance_reduction(engine, contract, market)
    fig_greeks(contract, market)
    print("Done.")


if __name__ == "__main__":
    main()
