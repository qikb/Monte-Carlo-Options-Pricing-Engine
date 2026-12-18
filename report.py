"""Regenerate the README figures and CSVs offline from the original AAPL snapshot."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from pricing import EXAMPLE, METHODS, black_scholes, simulate, terminal_prices

OUTPUT = Path(__file__).resolve().parent / "output"
PATHS = 100_000
SEED = 42
REPEATS = 100
BUDGETS = (2_000, 5_000, 10_000, 25_000, 50_000, 100_000)
# Chart conventions from Morgan Stanley's February 28, 2025 board materials
# (SEC exhibit 99(c)(13), pp. 14, 26, 29 and 32). See the README for the filing.
BLUE, CYAN, RED = "#005A9C", "#009ACD", "#B4141C"
RULE, GRID = "#969696", "#C7C7C7"
LEFT, RIGHT = 0.055, 0.945
LABELS = {
    "plain": "Independent draws",
    "paired": "Antithetic pairs",
    "control": "Pairs with control variate and parity",
}
MONEY = FuncFormatter(lambda x, _: f"${x:,.0f}")
TYPE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
    "text.parse_math": False,
}


def table(filename, columns, rows):
    """Write rows and a header to a UTF-8 CSV in the report directory."""
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def rule(fig, x1, y1, x2, y2, color=RULE, width=0.65):
    """Draw a rule between two figure-relative points and return nothing."""
    fig.add_artist(Line2D([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt"))


def figure(number, title, source, note, height=6.4):
    """Build a numbered exhibit with a title, source and note. Return the figure."""
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(LEFT, 1 - 0.31 / height, "Monte Carlo Options Pricing Engine", size=13)
    rule(fig, LEFT, 1 - 0.46 / height, RIGHT, 1 - 0.46 / height)
    y = 1 - 0.72 / height
    fig.add_artist(Ellipse((0.032, y), 0.37 / 11, 0.37 / height, color=CYAN))
    fig.text(0.032, y, str(number), ha="center", va="center", color="white", size=15, weight="bold")
    fig.text(LEFT, y, title, va="center", fontsize=22, weight="bold")

    for dy, label, text in [(0.65, "Source:", source), (0.48, "Note:", note)]:
        fig.text(LEFT, dy / height, label, size=9, weight="bold")
        fig.text(0.11, dy / height, text, size=9)
    rule(fig, LEFT, 0.36 / height, RIGHT, 0.36 / height)
    fig.text(RIGHT - 0.033, 0.15 / height, "EUROPEAN OPTIONS ANALYSIS", ha="right", size=9)
    fig.text(RIGHT, 0.15 / height, str(number), ha="right", size=9)
    return fig


def band(fig, left, right, title, units):
    """Place the page 32 comparison header and unit label over a chart."""
    y = 1 - 1.37 / fig.get_figheight()
    fig.add_artist(Rectangle((left, y), right - left, 0.29 / fig.get_figheight(), color=BLUE))
    fig.text(
        (left + right) / 2,
        y + 0.145 / fig.get_figheight(),
        title,
        size=11.5,
        color="white",
        weight="bold",
        ha="center",
        va="center",
    )
    fig.text(left, y - 0.22 / fig.get_figheight(), units, size=10.5)


def style(ax, guides=False):
    """Format the given axes with a thin baseline and optional horizontal bar-chart guides."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set(color=GRID, linewidth=0.8)
    ax.tick_params(length=0, labelsize=10.5, pad=6)
    ax.set_axisbelow(True)
    if guides:
        ax.grid(axis="y", color=GRID, linewidth=0.6)


def legend(fig, ax):
    """Place the series from one axis in a single legend above the source notes."""
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02 / fig.get_figheight()),
        fontsize=11,
    )


def save(fig, name):
    """Write a sharp PNG from the supplied figure and close it."""
    fig.savefig(OUTPUT / name, dpi=200)
    plt.close(fig)


def payoff_figure(c):
    """Show terminal probability mass and dollar payoffs on aligned stock price axes."""
    samples = terminal_prices(c, np.random.default_rng(SEED).standard_normal(PATHS))
    above = np.mean(samples > c.strike)
    fig = figure(
        1,
        "AAPL Stock Price Distribution and Option Payoffs",
        f"Monte Carlo simulation of {PATHS:,} risk-neutral stock prices (seed {SEED}).",
        "The dashed line marks the strike. Payoffs exclude the premium. Simulated frequencies are not market forecasts.",
        height=7.6,
    )
    fig.text(
        LEFT,
        0.845,
        f"European Options | ${c.spot:.2f} Spot Price | ${c.strike:g} Strike | {c.days} Days to Expiration",
        size=14,
        color=CYAN,
        weight="bold",
    )
    top = fig.add_axes([0.104, 0.545, 0.835, 0.20])
    bottom = fig.add_axes([0.104, 0.157, 0.835, 0.235], sharex=top)
    for y, heading, units in [
        (0.79, "Stock Price at Expiration", "Share of simulations in each $2 interval"),
        (0.445, "Payoff at Expiration", "Dollars per share"),
    ]:
        fig.text(LEFT, y, heading, color=CYAN, weight="bold", size=12)
        fig.text(LEFT, y - 0.029, units, size=10.5)

    # Include every draw and put the strike on a bin boundary.
    low = 20 * np.floor(samples.min() / 20)
    high = 20 * np.ceil(samples.max() / 20)
    edges = np.arange(low, high + 2, 2)
    counts, _ = np.histogram(samples, edges)
    top.bar(edges[:-1] + 1, counts / PATHS, width=1.7, color=BLUE)
    top.set_yticks(np.arange(0, 0.051, 0.01))
    top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    top.text(
        0.975,
        0.88,
        f"Below strike:  {1 - above:.1%}\nAbove strike:  {above:.1%}",
        transform=top.transAxes,
        va="top",
        ha="right",
        linespacing=1.45,
        size=11,
        bbox={"boxstyle": "square,pad=0.5", "fc": "white", "ec": BLUE, "lw": 1.4, "ls": "--"},
    )
    bottom.plot([low, c.strike], [c.strike - low, 0], color=RED, lw=2.2)
    bottom.plot([c.strike, high], [0, high - c.strike], color=BLUE, lw=2.5)
    bottom.text(low + 8, c.strike - low + 5, "Put", weight="bold", color=RED)
    bottom.text(high - 30, high - c.strike - 5, "Call", weight="bold", color=BLUE)
    bottom.set_ylim(0, high - c.strike)
    bottom.yaxis.set_major_formatter(MONEY)
    for ax in (top, bottom):
        style(ax, guides=True)
        ax.axvline(c.strike, color=CYAN, lw=1.5, ls="--")
    bottom.set_xticks(np.arange(low, high + 1, 20))
    bottom.set_xlim(low, high)
    bottom.xaxis.set_major_formatter(MONEY)
    save(fig, "payoffs.png")


def convergence(c):
    """Measure price RMSE and interval coverage against Black-Scholes over equal path budgets."""
    reference = black_scholes(c)["Price"]
    rows = []
    fig = figure(
        2,
        "AAPL Call Pricing Error by Simulation Method",
        f"Monte Carlo estimates compared with Black-Scholes over {REPEATS} random seeds per method and budget.",
        "Both axes use logarithmic scales. The simulation budget includes pilot draws for the control variate.",
    )
    band(fig, LEFT, RIGHT, "Root Mean Squared Error vs. Black-Scholes", "Cents per share")
    ax = fig.add_axes([0.102, 0.29, 0.795, 0.42])
    style(ax)
    for method, color in zip(METHODS, (RED, CYAN, BLUE)):
        series = []
        for paths in BUDGETS:
            runs = [simulate(c, paths, seed, method) for seed in range(REPEATS)]
            for leg, target in zip(("call", "put"), reference):
                estimates = [getattr(run, leg) for run in runs]
                errors = np.array([est.price - target for est in estimates])
                rmse = np.sqrt(np.mean(errors**2))
                intervals = [est.interval for est in estimates if est.interval is not None]
                covered = sum(lo <= target <= hi for lo, hi in intervals)
                rows.append(
                    (
                        method,
                        leg,
                        paths,
                        REPEATS,
                        f"{rmse:.9f}",
                        f"{errors.mean():.9f}",
                        len(intervals),
                        covered,
                    )
                )
                if leg == "call":
                    series.append(rmse * 100)
        ax.plot(
            BUDGETS,
            series,
            color=color,
            lw=2.6 if method == "control" else 1.9,
            marker="o",
            ms=4,
            clip_on=False,
            label=LABELS[method],
        )
        ax.annotate(
            f"{series[-1]:.2f}",
            (BUDGETS[-1], series[-1]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=color,
            size=11,
            weight="bold",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(BUDGETS, [f"{n:,}" for n in BUDGETS])
    ax.set_yticks([0.3, 1, 3, 10, 30, 50], ["0.3", "1", "3", "10", "30", "50"])
    ax.minorticks_off()
    ax.set_xlim(BUDGETS[0], BUDGETS[-1])
    ax.set_ylim(0.26, 55)
    ax.set_xlabel("Simulated stock prices per run", labelpad=6, size=11)
    legend(fig, ax)
    save(fig, "convergence.png")
    table(
        "convergence.csv",
        [
            "method",
            "leg",
            "paths",
            "seeds",
            "rmse_usd",
            "mean_error_usd",
            "intervals_reported",
            "intervals_covering_bsm",
        ],
        rows,
    )


def price_scenarios(c):
    """Write analytical spot/volatility scenarios for both legs and show the call price grid."""
    spots = [190, 205, 220, 235, c.spot, 260, 275]
    vols = [0.35, 0.30, 0.25, 0.20, c.vol, 0.12]
    rows = []
    for vol in vols:
        for spot in spots:
            call, put = black_scholes(replace(c, spot=spot, vol=vol))["Price"]
            rows.append((spot, vol, call, put))
    table("scenarios.csv", ["spot_usd", "annual_volatility", "call_usd", "put_usd"], rows)
    grid = np.array([r[2] for r in rows]).reshape(len(vols), len(spots))
    fig = figure(
        3,
        "AAPL Call Price Sensitivity Analysis",
        "Black-Scholes calculations using the fixed AAPL example.",
        "The circled cell is the base case. Only the stock price and annual volatility change across the table.",
        height=6.8,
    )
    fig.text(
        LEFT,
        0.824,
        "European Call | Stock Price and Annual Volatility",
        color=CYAN,
        weight="bold",
        size=14,
    )
    rule(fig, 0.255, 0.765, 0.255, 0.153, GRID)
    for x, text in [(LEFT, "Key Assumptions"), (0.28, "Implied Call Value")]:
        fig.text(x, 0.745, text, weight="bold", color=CYAN, size=12)
    fig.text(0.28, 0.712, "Dollars per share", size=10.5)
    inputs = [
        ("Spot price", f"${c.spot:.2f}"),
        ("Annual volatility", f"{c.vol:.2%}"),
        ("Strike price", f"${c.strike:.2f}"),
        ("Time to expiration", f"{c.days} days"),
        ("Risk-free rate", f"{c.rate:.2%}"),
        ("Dividend yield", f"{c.dividend:.2%}"),
    ]
    for i, (label, value) in enumerate(inputs):
        y = 0.675 - i * 0.092
        fig.text(LEFT, y, "\u2022", color=CYAN, weight="bold")
        fig.text(LEFT + 0.014, y, label, size=11)
        fig.text(LEFT + 0.014, y - 0.035, value, weight="bold", size=11)

    # Group the spot columns under one heading, as in the sensitivity exhibit.
    ax = fig.add_axes([0.28, 0.153, RIGHT - 0.28, 0.535])
    ax.set_axis_off()
    nrows, ncols = grid.shape
    ax.set_xlim(-1.24, ncols)
    ax.set_ylim(nrows, -1.95)
    ax.add_patch(Rectangle((0, -1.95), ncols, 0.69, fc="#F4F0DF"))
    ax.hlines([-1.95, -1.26], 0, ncols, color=RULE, lw=0.7)
    ax.text(ncols / 2, -1.61, "AAPL Stock Price", weight="bold", va="center", ha="center")
    ax.text(-0.62, -0.63, "Annual\nVolatility", size=10, weight="bold", va="center", ha="center")
    for j, spot in enumerate(spots):
        ax.text(j + 0.5, -0.63, f"${spot:g}", ha="center", va="center", size=10.5, weight="bold")
    base_row, base_col = vols.index(c.vol), spots.index(c.spot)
    ax.axhspan(base_row, base_row + 1, color="#C9EFFF", lw=0)
    ax.hlines(range(nrows + 1), -1.24, ncols, color=RULE, lw=0.65, clip_on=False)
    for i, vol in enumerate(vols):
        ax.text(
            -0.62,
            i + 0.5,
            f"{vol:.2%}",
            ha="center",
            va="center",
            weight="bold" if i == base_row else "normal",
        )
    for (i, j), value in np.ndenumerate(grid):
        ax.text(
            j + 0.5,
            i + 0.5,
            f"${value:.2f}" if value >= 0.005 else "<$0.01",
            ha="center",
            va="center",
            size=10.5,
            weight="bold" if i == base_row else "normal",
        )
    ax.add_patch(Ellipse((base_col + 0.5, base_row + 0.5), 0.96, 0.71, fill=False, ec=RED, lw=1.5))
    save(fig, "scenarios.png")


def greeks(c):
    """Plot delta and gamma for three expiries at the saved strike, volatility and carry."""
    fig = figure(
        4,
        "AAPL Call Sensitivities by Time to Expiration",
        f"Black-Scholes calculations at {c.vol:.2%} annual volatility, a {c.rate:.2%} rate and a {c.dividend:.2%} dividend yield.",
        f"The dashed line marks the ${c.strike:g} strike. Gamma measures how quickly delta changes as the stock price moves.",
        height=6.0,
    )
    spots = np.linspace(165, 285, 481)
    left = fig.add_axes([0.099, 0.31, 0.365, 0.38])
    right = fig.add_axes([0.566, 0.31, 0.365, 0.38])
    band(fig, LEFT, 0.481, "Call Delta", "Change in call value per $1 move in the stock")
    band(fig, 0.519, RIGHT, "Call Gamma", "Change in delta per $1 move in the stock")
    for days, color in [(7, BLUE), (30, RED), (90, CYAN)]:
        stats = [black_scholes(replace(c, spot=s, days=days)) for s in spots]
        for ax, name in ((left, "Delta"), (right, "Gamma")):
            ax.plot(
                spots,
                [value[name][0] for value in stats],
                color=color,
                lw=2.5 if days == 7 else 1.9,
                label=f"{days} days",
            )
    for ax in (left, right):
        style(ax)
        ax.axvline(c.strike, lw=1.0, color=RULE, ls="--", zorder=1)
        ax.set_xlim(spots[0], spots[-1])
        ax.set_xticks([180, 200, 220, 240, 260, 280])
        ax.xaxis.set_major_formatter(MONEY)
        ax.set_xlabel("AAPL stock price", labelpad=6, size=11)
    left.set_ylim(-0.015, 1.025)
    right.set_ylim(-0.001, 0.085)
    legend(fig, left)
    save(fig, "greeks.png")


@matplotlib.rc_context(TYPE)
def main():
    """Regenerate the example tables and graphics without making a market data request."""
    OUTPUT.mkdir(exist_ok=True)
    c = EXAMPLE
    table(
        "inputs.csv",
        [
            "ticker",
            "spot",
            "strike",
            "calendar_days",
            "volatility",
            "rate",
            "dividend_yield",
            "paths",
            "seed",
        ],
        [("AAPL", c.spot, c.strike, c.days, c.vol, c.rate, c.dividend, PATHS, SEED)],
    )
    exact = black_scholes(c)
    results = []
    for method in METHODS:
        run = simulate(c, PATHS, SEED, method)
        for leg, est, target in zip(("call", "put"), (run.call, run.put), exact["Price"]):
            results.append(
                (
                    method,
                    leg,
                    PATHS,
                    SEED,
                    run.pilot_paths,
                    run.units,
                    est.price,
                    target,
                    est.se,
                    *est.interval,
                    est.price - target,
                )
            )
    table(
        "prices.csv",
        [
            "method",
            "leg",
            "paths",
            "seed",
            "pilot_paths",
            "independent_units",
            "estimate_usd",
            "bsm_usd",
            "se_usd",
            "lower_95_usd",
            "upper_95_usd",
            "error_usd",
        ],
        results,
    )
    table(
        "greeks.csv",
        ["sensitivity", "call", "put"],
        [(k, *v) for k, v in exact.items() if k != "Price"],
    )
    payoff_figure(c)
    convergence(c)
    price_scenarios(c)
    greeks(c)
    print(f"Saved four figures and five CSVs in {OUTPUT}")


if __name__ == "__main__":
    main()
