"""Regenerate the README figures and CSVs offline from the original AAPL snapshot."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from pricing import EXAMPLE, METHODS, black_scholes, simulate, terminal_prices

OUTPUT = Path(__file__).resolve().parent / "output"
PATHS = 100_000
SEED = 42
REPEATS = 100
BUDGETS = (2_000, 5_000, 10_000, 25_000, 50_000, 100_000)
INK, MUTED, GRID = "#162E43", "#486379", "#DEE6E9"
CALL, PUT, BLUE = "#007866", "#B94423", "#295892"
LABELS = {"plain": "Independent", "paired": "Paired", "control": "Paired + control"}
MONEY = FuncFormatter(lambda x, _: f"${x:,.0f}")


def table(filename, columns, rows):
    """Write rows and a header to a UTF-8 CSV in the report directory."""
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def figure(number, title, subtitle, height=5.4):
    """Return a figure with a shared heading and a short description of the experiment."""
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(
        0.055,
        1 - 0.34 / height,
        f"{number:02d}   /   AAPL    +    EUROPEAN OPTIONS",
        fontsize=10,
        color=CALL,
        weight="bold",
    )
    fig.text(0.055, 1 - 0.78 / height, title, fontsize=21, color=INK, weight="bold")
    fig.text(0.055, 1 - 1.13 / height, subtitle, fontsize=12, color=MUTED, parse_math=False)
    return fig


def style(ax):
    """Give the supplied plot light horizontal guides and legible ticks."""
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, length=0, labelsize=11, pad=7)


def save(fig, name):
    """Write a sharp PNG from the supplied figure and close it."""
    fig.savefig(OUTPUT / name, dpi=170)
    plt.close(fig)


def payoff_figure(c):
    """Show terminal probability mass and dollar payoffs on aligned stock price axes."""
    samples = terminal_prices(c, np.random.default_rng(SEED).standard_normal(PATHS))
    above = np.mean(samples > c.strike)
    fig = figure(
        1,
        "Why the call costs more than the put",
        f"Spot ${c.spot:.2f}    /    Strike ${c.strike:.0f}    /    {c.days} days    /    {PATHS:,} simulated prices",
        7.0,
    )
    top = fig.add_axes([0.09, 0.535, 0.86, 0.235])
    bottom = fig.add_axes([0.09, 0.16, 0.86, 0.26], sharex=top)
    edges = np.arange(176, 344, 2)
    counts, _ = np.histogram(samples, edges)
    top.bar(
        edges[:-1] + 1,
        counts / PATHS,
        width=1.85,
        color=np.where(edges[:-1] < c.strike, PUT, CALL),
        alpha=0.88,
    )
    top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    top.tick_params(labelbottom=False)
    top.text(
        0,
        1.07,
        "Share of simulations per $2 interval",
        transform=top.transAxes,
        weight="bold",
        color=INK,
        size=11,
    )
    for x, pct, name, color in [
        (180, 1 - above, "below strike", PUT),
        (289, above, "above strike", CALL),
    ]:
        top.text(x, 0.029, f"{pct:.1%}", size=17, weight="bold", color=color)
        top.text(x, 0.023, name, size=11, color=color)
    bottom.text(
        0,
        1.07,
        "Exercise payoff per share",
        transform=bottom.transAxes,
        weight="bold",
        color=INK,
        size=11,
    )
    s = np.linspace(175, 345, 681)
    for y, color in [(np.maximum(c.strike - s, 0), PUT), (np.maximum(s - c.strike, 0), CALL)]:
        bottom.fill_between(s, y, color=color, alpha=0.09)
        visible = (y > 0) | (s == c.strike)
        bottom.plot(s[visible], y[visible], lw=2.6, color=color)
    bottom.text(183, 47, "Put payoff", color=PUT, weight="bold", size=12)
    bottom.text(285, 94, "Call payoff", color=CALL, weight="bold", size=12)
    bottom.text(c.strike + 3, 95, "Strike  $220", color=INK, size=11)
    bottom.set_ylim(0, 127)
    for ax in (top, bottom):
        style(ax)
        ax.axvline(c.strike, color=INK, lw=1.3, ls=(0, (4, 3)))
        ax.set_xlim(176, 342)
    bottom.xaxis.set_major_formatter(MONEY)
    bottom.yaxis.set_major_formatter(MONEY)
    bottom.set_xlabel("Stock price at expiration", labelpad=9, color=INK, size=12)
    fig.text(
        0.055,
        0.023,
        "Risk-neutral simulation. The histogram shows the central price range. Payoffs exclude the premium.",
        size=10,
        color=MUTED,
    )
    save(fig, "payoffs.png")


def convergence(c):
    """Measure price RMSE and interval coverage against Black-Scholes over equal path budgets."""
    reference = black_scholes(c)["Price"]
    rows = []
    fig = figure(
        2,
        "How much does the simulation miss by?",
        f"Call price error in cents    /    {REPEATS} seeds per point    /    Lower is better",
    )
    ax = fig.add_axes([0.09, 0.20, 0.65, 0.515])
    style(ax)
    for method, color, marker in zip(METHODS, (MUTED, BLUE, CALL), ("s", "D", "o")):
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
        ax.plot(BUDGETS, series, color=color, marker=marker, ms=7, linewidth=2.4)
        ax.annotate(
            f"{LABELS[method]}\n{series[-1]:.2f} cents",
            (BUDGETS[-1], series[-1]),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            color=color,
            size=12,
            weight="bold",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(BUDGETS, [f"{n // 1000}k" for n in BUDGETS])
    ax.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlim(1750, 103000)
    ax.set_ylim(0.23, 63)
    ax.set_xlabel(
        "Total simulated prices per run, including the pilot", size=12, color=INK, labelpad=10
    )
    fig.text(
        0.055,
        0.034,
        "Both axes use a log scale. Error is the root mean squared difference from the formula price.",
        color=MUTED,
        size=10,
    )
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
        "What changes the price of the call?",
        "Black-Scholes price per share    /    $220 strike    /    90 days left    /    All other inputs held fixed",
        6,
    )
    ax = fig.add_axes([0.13, 0.16, 0.83, 0.575])
    cmap = LinearSegmentedColormap.from_list("price", ["#F1F7F6", "#A9DED2", "#308E84", "#0D3946"])
    ax.imshow(grid, cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(len(spots)), [f"${s:g}" for s in spots])
    ax.set_yticks(range(len(vols)), [f"{v * 100:g}%" for v in vols])
    ax.set_ylabel("Annual volatility", color=INK, size=12, labelpad=9)
    ax.set_xlabel("Stock price today", color=INK, size=12, labelpad=9)
    ax.tick_params(labelsize=11, colors=MUTED, length=0, pad=8)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(grid):
        selected = vols[i] == c.vol and spots[j] == c.spot
        ax.add_patch(
            plt.Rectangle(
                (j - 0.5, i - 0.5),
                1,
                1,
                fill=False,
                ec=PUT if selected else "white",
                lw=3 if selected else 1,
                zorder=4 if selected else 2,
            )
        )
        label = f"${value:.2f}" if value >= 0.005 else "<$0.01"
        ax.text(
            j,
            i,
            label,
            va="center",
            ha="center",
            color="white" if value > 0.66 * grid.max() else INK,
            size=11.5,
            weight="bold" if selected else "normal",
        )
    fig.text(
        0.055, 0.027, "The outlined cell uses the original example inputs.", color=PUT, size=10
    )
    save(fig, "scenarios.png")


def greeks(c):
    """Plot delta and gamma for three expiries at the saved strike, volatility and carry."""
    fig = figure(
        4,
        "How does time left change the call's sensitivity?",
        "Call sensitivities by time to expiry    /    Dashed lines mark the $220 strike",
        5.6,
    )
    spots = np.linspace(165, 285, 481)
    left = fig.add_axes([0.085, 0.205, 0.385, 0.44])
    right = fig.add_axes([0.57, 0.205, 0.385, 0.44])
    for days, color in [(7, PUT), (30, BLUE), (90, CALL)]:
        stats = [black_scholes(replace(c, spot=s, days=days)) for s in spots]
        for ax, name in ((left, "Delta"), (right, "Gamma")):
            ax.plot(
                spots,
                [value[name][0] for value in stats],
                color=color,
                lw=2.4,
                label=f"{days} days",
            )
    for ax, title in [(left, "Delta"), (right, "Gamma")]:
        style(ax)
        ax.axvline(c.strike, lw=1.1, color=INK, ls="--")
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=9)
        ax.set_xticks([180, 220, 260])
        ax.xaxis.set_major_formatter(MONEY)
        ax.set_ylim(bottom=-0.001)
        ax.set_xlabel("Stock price today", labelpad=7, size=11, color=MUTED)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        fontsize=11,
        labelcolor=INK,
    )
    save(fig, "greeks.png")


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
