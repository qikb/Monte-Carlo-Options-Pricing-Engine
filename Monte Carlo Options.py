#!/usr/bin/env python3
"""Monte Carlo European option pricing engine.

The script supports two modes:
1. Live-market mode with yfinance inputs.
2. Reproducible classroom mode with explicit spot, volatility, and rate inputs.

It prices European calls and puts with a risk-neutral Geometric Brownian Motion
simulation, compares the estimates with Black-Scholes, reports Greeks, and saves
diagnostic graphs for a project write-up.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yfinance as yf


TRADING_DAYS = 252
CALENDAR_DAYS = 365
_NORMAL = NormalDist()


@dataclass(frozen=True)
class MarketInputs:
    ticker: str
    spot: float
    strike: float
    days_to_expiry: int
    risk_free_rate: float
    volatility: float
    simulations: int
    steps: int
    seed: int
    data_source: str

    @property
    def time_to_expiry(self) -> float:
        return self.days_to_expiry / CALENDAR_DAYS


@dataclass(frozen=True)
class MonteCarloResult:
    call_price: float
    put_price: float
    call_standard_error: float
    put_standard_error: float
    call_confidence_interval: tuple[float, float]
    put_confidence_interval: tuple[float, float]
    black_scholes_call: float
    black_scholes_put: float
    terminal_mean: float
    terminal_median: float
    terminal_percentiles: tuple[float, float, float]
    probability_finish_itm_call: float
    probability_finish_itm_put: float


@dataclass(frozen=True)
class Greeks:
    call_delta: float
    put_delta: float
    gamma: float
    call_theta: float
    put_theta: float
    vega: float
    call_rho: float
    put_rho: float


def normal_cdf(value: float) -> float:
    return _NORMAL.cdf(value)


def normal_pdf(value: float) -> float:
    return _NORMAL.pdf(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Price European call and put options with Monte Carlo simulation "
            "and Black-Scholes diagnostics."
        )
    )
    parser.add_argument("--ticker", help="Ticker symbol, for labeling or live yfinance data.")
    parser.add_argument("--spot", type=float, help="Current stock price. If omitted, yfinance is used.")
    parser.add_argument("--strike", type=float, help="Option strike price.")
    parser.add_argument(
        "--days",
        type=int,
        help="Calendar days to option expiration.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        help="Continuously compounded risk-free rate as a decimal, e.g. 0.0425.",
    )
    parser.add_argument(
        "--volatility",
        type=float,
        help="Annualized volatility as a decimal, e.g. 0.24.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=100_000,
        help="Number of Monte Carlo paths to simulate.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Number of time steps in each simulated path. Defaults to trading days in the option life.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible paths.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where the report and graphs should be saved.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip graph generation and only print/save the text report.",
    )
    parser.add_argument(
        "--plot-paths",
        type=int,
        default=75,
        help="Number of sample price paths to display in the path graph.",
    )
    return parser.parse_args()


def prompt_for_missing_args(args: argparse.Namespace) -> argparse.Namespace:
    """Keep the original beginner-friendly interactive workflow available."""
    if not args.ticker:
        args.ticker = input("Enter ticker symbol (e.g. AAPL, TSLA, NVDA): ").upper().strip()

    if args.spot is None or args.volatility is None or args.rate is None:
        fetched = fetch_live_market_data(args.ticker)
        args.spot = args.spot if args.spot is not None else fetched["spot"]
        args.volatility = args.volatility if args.volatility is not None else fetched["volatility"]
        args.rate = args.rate if args.rate is not None else fetched["risk_free_rate"]
        args.data_source = fetched["data_source"]
    else:
        args.data_source = "manual inputs supplied by the user"

    if args.strike is None:
        args.strike = float(
            input(f"\nCurrent price of {args.ticker}: ${args.spot:.2f} | Enter strike price: $")
        )
    if args.days is None:
        args.days = int(input("Enter time to expiration in days (e.g. 30, 60, 90): "))

    return args


def fetch_live_market_data(ticker: str) -> dict[str, float | str]:
    stock = yf.Ticker(ticker)
    hist = stock.history(period="1y", auto_adjust=True)
    if hist.empty or "Close" not in hist:
        raise ValueError(
            f"No price history returned for {ticker}. Try explicit --spot, --volatility, and --rate inputs."
        )

    close_prices = hist["Close"].dropna()
    spot = float(close_prices.iloc[-1])

    daily_returns = close_prices.pct_change().dropna()
    if len(daily_returns) < 20:
        raise ValueError(
            f"Not enough return history for {ticker}. Try explicit --volatility input."
        )

    # A 20-trading-day realized volatility is close to a one-month market lookback.
    volatility = float(daily_returns.tail(20).std() * np.sqrt(TRADING_DAYS))

    treasury = yf.Ticker("^TNX").history(period="5d")
    if treasury.empty or "Close" not in treasury:
        raise ValueError("No Treasury yield data returned. Try explicit --rate input.")

    risk_free_rate = float(treasury["Close"].dropna().iloc[-1] / 100)
    return {
        "spot": spot,
        "volatility": volatility,
        "risk_free_rate": risk_free_rate,
        "data_source": "latest yfinance close, 20-day realized volatility, and ^TNX yield",
    }


def build_market_inputs(args: argparse.Namespace) -> MarketInputs:
    args = prompt_for_missing_args(args)
    ticker = args.ticker.upper().strip()
    days_to_expiry = int(args.days)
    time_to_expiry = days_to_expiry / CALENDAR_DAYS
    default_steps = max(1, int(round(TRADING_DAYS * time_to_expiry)))

    inputs = MarketInputs(
        ticker=ticker,
        spot=float(args.spot),
        strike=float(args.strike),
        days_to_expiry=days_to_expiry,
        risk_free_rate=float(args.rate),
        volatility=float(args.volatility),
        simulations=int(args.simulations),
        steps=int(args.steps or default_steps),
        seed=int(args.seed),
        data_source=str(args.data_source),
    )
    validate_inputs(inputs)
    return inputs


def validate_inputs(inputs: MarketInputs) -> None:
    positive_fields = {
        "spot": inputs.spot,
        "strike": inputs.strike,
        "days_to_expiry": inputs.days_to_expiry,
        "volatility": inputs.volatility,
        "simulations": inputs.simulations,
        "steps": inputs.steps,
    }
    invalid = [name for name, value in positive_fields.items() if value <= 0]
    if invalid:
        raise ValueError(f"These inputs must be positive: {', '.join(invalid)}")


def simulate_price_paths(inputs: MarketInputs) -> np.ndarray:
    rng = np.random.default_rng(inputs.seed)
    dt = inputs.time_to_expiry / inputs.steps
    shocks = rng.standard_normal((inputs.simulations, inputs.steps))
    log_returns = (
        (inputs.risk_free_rate - 0.5 * inputs.volatility**2) * dt
        + inputs.volatility * np.sqrt(dt) * shocks
    )
    return inputs.spot * np.exp(np.cumsum(log_returns, axis=1))


def black_scholes_terms(inputs: MarketInputs) -> tuple[float, float]:
    sqrt_t = np.sqrt(inputs.time_to_expiry)
    d1 = (
        np.log(inputs.spot / inputs.strike)
        + (inputs.risk_free_rate + 0.5 * inputs.volatility**2) * inputs.time_to_expiry
    ) / (inputs.volatility * sqrt_t)
    d2 = d1 - inputs.volatility * sqrt_t
    return float(d1), float(d2)


def black_scholes_prices(inputs: MarketInputs) -> tuple[float, float]:
    d1, d2 = black_scholes_terms(inputs)
    discount = np.exp(-inputs.risk_free_rate * inputs.time_to_expiry)
    call = inputs.spot * normal_cdf(d1) - inputs.strike * discount * normal_cdf(d2)
    put = inputs.strike * discount * normal_cdf(-d2) - inputs.spot * normal_cdf(-d1)
    return float(call), float(put)


def calculate_greeks(inputs: MarketInputs) -> Greeks:
    d1, d2 = black_scholes_terms(inputs)
    sqrt_t = np.sqrt(inputs.time_to_expiry)
    discount = np.exp(-inputs.risk_free_rate * inputs.time_to_expiry)

    call_theta = (
        -(inputs.spot * normal_pdf(d1) * inputs.volatility) / (2 * sqrt_t)
        - inputs.risk_free_rate * inputs.strike * discount * normal_cdf(d2)
    ) / CALENDAR_DAYS
    put_theta = (
        -(inputs.spot * normal_pdf(d1) * inputs.volatility) / (2 * sqrt_t)
        + inputs.risk_free_rate * inputs.strike * discount * normal_cdf(-d2)
    ) / CALENDAR_DAYS

    return Greeks(
        call_delta=normal_cdf(d1),
        put_delta=normal_cdf(d1) - 1,
        gamma=normal_pdf(d1) / (inputs.spot * inputs.volatility * sqrt_t),
        call_theta=float(call_theta),
        put_theta=float(put_theta),
        vega=float(inputs.spot * normal_pdf(d1) * sqrt_t * 0.01),
        call_rho=float(inputs.strike * inputs.time_to_expiry * discount * normal_cdf(d2) * 0.01),
        put_rho=float(-inputs.strike * inputs.time_to_expiry * discount * normal_cdf(-d2) * 0.01),
    )


def price_options(inputs: MarketInputs, price_paths: np.ndarray) -> MonteCarloResult:
    terminal_prices = price_paths[:, -1]
    discount = np.exp(-inputs.risk_free_rate * inputs.time_to_expiry)

    call_payoffs = np.maximum(terminal_prices - inputs.strike, 0)
    put_payoffs = np.maximum(inputs.strike - terminal_prices, 0)
    discounted_call_payoffs = discount * call_payoffs
    discounted_put_payoffs = discount * put_payoffs

    call_price = float(discounted_call_payoffs.mean())
    put_price = float(discounted_put_payoffs.mean())
    call_standard_error = float(discounted_call_payoffs.std(ddof=1) / np.sqrt(inputs.simulations))
    put_standard_error = float(discounted_put_payoffs.std(ddof=1) / np.sqrt(inputs.simulations))
    black_scholes_call, black_scholes_put = black_scholes_prices(inputs)

    return MonteCarloResult(
        call_price=call_price,
        put_price=put_price,
        call_standard_error=call_standard_error,
        put_standard_error=put_standard_error,
        call_confidence_interval=(
            call_price - 1.96 * call_standard_error,
            call_price + 1.96 * call_standard_error,
        ),
        put_confidence_interval=(
            put_price - 1.96 * put_standard_error,
            put_price + 1.96 * put_standard_error,
        ),
        black_scholes_call=black_scholes_call,
        black_scholes_put=black_scholes_put,
        terminal_mean=float(terminal_prices.mean()),
        terminal_median=float(np.median(terminal_prices)),
        terminal_percentiles=tuple(float(x) for x in np.percentile(terminal_prices, [5, 50, 95])),
        probability_finish_itm_call=float(np.mean(terminal_prices > inputs.strike)),
        probability_finish_itm_put=float(np.mean(terminal_prices < inputs.strike)),
    )


def confidence_interval_text(interval: tuple[float, float]) -> str:
    return f"[${interval[0]:.4f}, ${interval[1]:.4f}]"


def format_report(inputs: MarketInputs, result: MonteCarloResult, greeks: Greeks) -> str:
    lines = [
        "",
        "=" * 72,
        f"MONTE CARLO OPTIONS PRICING ENGINE - {inputs.ticker}",
        "=" * 72,
        f"Data source:                 {inputs.data_source}",
        f"Stock Price (S):             ${inputs.spot:,.2f}",
        f"Strike Price (K):            ${inputs.strike:,.2f}",
        f"Time to Expiry:              {inputs.days_to_expiry} calendar days ({inputs.time_to_expiry:.4f} years)",
        f"Risk-Free Rate (r):          {inputs.risk_free_rate * 100:.2f}%",
        f"Volatility (sigma):          {inputs.volatility * 100:.2f}%",
        f"Simulations:                 {inputs.simulations:,}",
        f"Time Steps per Path:         {inputs.steps:,}",
        f"Random Seed:                 {inputs.seed}",
        "-" * 72,
        "OPTION VALUE ESTIMATES",
        "-" * 72,
        f"Monte Carlo Call Price:      ${result.call_price:.4f}",
        f"Monte Carlo Put Price:       ${result.put_price:.4f}",
        f"Call Std. Error:             ${result.call_standard_error:.4f}",
        f"Put Std. Error:              ${result.put_standard_error:.4f}",
        f"Call 95% Confidence Int.:    {confidence_interval_text(result.call_confidence_interval)}",
        f"Put 95% Confidence Int.:     {confidence_interval_text(result.put_confidence_interval)}",
        f"Black-Scholes Call Price:    ${result.black_scholes_call:.4f}",
        f"Black-Scholes Put Price:     ${result.black_scholes_put:.4f}",
        "-" * 72,
        "SIMULATED TERMINAL PRICE DISTRIBUTION",
        "-" * 72,
        f"Mean Terminal Price:         ${result.terminal_mean:.4f}",
        f"Median Terminal Price:       ${result.terminal_median:.4f}",
        f"5th / 50th / 95th Percentile:${result.terminal_percentiles[0]:.4f} / "
        f"${result.terminal_percentiles[1]:.4f} / ${result.terminal_percentiles[2]:.4f}",
        f"Prob. Call Finishes ITM:     {result.probability_finish_itm_call * 100:.2f}%",
        f"Prob. Put Finishes ITM:      {result.probability_finish_itm_put * 100:.2f}%",
        "-" * 72,
        "BLACK-SCHOLES GREEKS",
        "-" * 72,
        f"{'Greek':<12}{'Call':>14}{'Put':>14}",
        f"{'Delta':<12}{greeks.call_delta:>14.4f}{greeks.put_delta:>14.4f}",
        f"{'Gamma':<12}{greeks.gamma:>14.4f}{greeks.gamma:>14.4f}",
        f"{'Theta/day':<12}{greeks.call_theta:>14.4f}{greeks.put_theta:>14.4f}",
        f"{'Vega/1% vol':<12}{greeks.vega:>14.4f}{greeks.vega:>14.4f}",
        f"{'Rho/1% rate':<12}{greeks.call_rho:>14.4f}{greeks.put_rho:>14.4f}",
        "-" * 72,
        "PLAIN-ENGLISH INTERPRETATION",
        "-" * 72,
        (
            f"A call delta of {greeks.call_delta:.2f} means the call is expected to move "
            f"about ${greeks.call_delta:.2f} for a $1 move in the stock, holding the other "
            "inputs constant."
        ),
        (
            f"A put delta of {greeks.put_delta:.2f} means the put tends to gain value when "
            "the stock falls."
        ),
        (
            f"The call theta of ${greeks.call_theta:.4f} per day estimates daily time decay "
            "from being one day closer to expiration."
        ),
        (
            f"Vega of ${greeks.vega:.4f} means a one-percentage-point increase in implied "
            "volatility would add roughly that amount to either option's value."
        ),
        "=" * 72,
    ]
    return "\n".join(lines)


def save_report(report: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "monte_carlo_report.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    return report_path


def plot_sample_paths(inputs: MarketInputs, price_paths: np.ndarray, output_dir: Path, plot_paths: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    display_count = min(plot_paths, inputs.simulations)
    time_grid = np.linspace(0, inputs.days_to_expiry, inputs.steps)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time_grid, price_paths[:display_count].T, color="#2a6fbb", alpha=0.18, linewidth=0.9)
    ax.axhline(inputs.strike, color="#c43d3d", linestyle="--", linewidth=1.5, label=f"Strike (${inputs.strike:.2f})")
    ax.set_title(f"{inputs.ticker} Simulated Price Paths")
    ax.set_xlabel("Calendar Days Until Expiration")
    ax.set_ylabel("Simulated Stock Price ($)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = output_dir / "simulated_price_paths.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_terminal_distribution(inputs: MarketInputs, price_paths: np.ndarray, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    terminal_prices = price_paths[:, -1]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(terminal_prices, bins=70, color="#3c8dbc", alpha=0.78, edgecolor="white")
    ax.axvline(inputs.strike, color="#c43d3d", linestyle="--", linewidth=2, label=f"Strike (${inputs.strike:.2f})")
    ax.axvline(np.mean(terminal_prices), color="#222222", linestyle="-", linewidth=1.5, label="Mean terminal price")
    ax.set_title(f"{inputs.ticker} Terminal Price Distribution")
    ax.set_xlabel("Stock Price at Expiration ($)")
    ax.set_ylabel("Number of Simulations")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = output_dir / "terminal_price_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_convergence(inputs: MarketInputs, price_paths: np.ndarray, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    terminal_prices = price_paths[:, -1]
    discount = np.exp(-inputs.risk_free_rate * inputs.time_to_expiry)
    call_payoffs = discount * np.maximum(terminal_prices - inputs.strike, 0)
    put_payoffs = discount * np.maximum(inputs.strike - terminal_prices, 0)
    path_counts = np.arange(1, inputs.simulations + 1)
    call_running = np.cumsum(call_payoffs) / path_counts
    put_running = np.cumsum(put_payoffs) / path_counts
    bs_call, bs_put = black_scholes_prices(inputs)

    sample_points = unique_ints(
        np.geomspace(50, inputs.simulations, num=350).astype(int),
        max_value=inputs.simulations,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(sample_points, call_running[sample_points - 1], label="Monte Carlo call", color="#1f77b4")
    ax.plot(sample_points, put_running[sample_points - 1], label="Monte Carlo put", color="#ff7f0e")
    ax.axhline(bs_call, color="#1f77b4", linestyle="--", alpha=0.65, label="Black-Scholes call")
    ax.axhline(bs_put, color="#ff7f0e", linestyle="--", alpha=0.65, label="Black-Scholes put")
    ax.set_xscale("log")
    ax.set_title("Monte Carlo Price Convergence")
    ax.set_xlabel("Number of Simulated Paths (log scale)")
    ax.set_ylabel("Option Price Estimate ($)")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()

    path = output_dir / "price_convergence.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_payoff_diagram(inputs: MarketInputs, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    low = max(0.01, inputs.spot * 0.55)
    high = inputs.spot * 1.55
    terminal_grid = np.linspace(low, high, 300)
    call_payoff = np.maximum(terminal_grid - inputs.strike, 0)
    put_payoff = np.maximum(inputs.strike - terminal_grid, 0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(terminal_grid, call_payoff, label="Call payoff", color="#1f77b4", linewidth=2)
    ax.plot(terminal_grid, put_payoff, label="Put payoff", color="#ff7f0e", linewidth=2)
    ax.axvline(inputs.strike, color="#c43d3d", linestyle="--", linewidth=1.5, label=f"Strike (${inputs.strike:.2f})")
    ax.set_title("European Option Payoff at Expiration")
    ax.set_xlabel("Stock Price at Expiration ($)")
    ax.set_ylabel("Payoff Before Discounting ($)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = output_dir / "option_payoff_diagram.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def unique_ints(values: Iterable[int], max_value: int) -> np.ndarray:
    clipped = np.clip(np.asarray(list(values), dtype=int), 1, max_value)
    return np.unique(clipped)


def generate_plots(
    inputs: MarketInputs,
    price_paths: np.ndarray,
    output_dir: Path,
    plot_paths: int,
) -> list[Path]:
    return [
        plot_sample_paths(inputs, price_paths, output_dir, plot_paths),
        plot_terminal_distribution(inputs, price_paths, output_dir),
        plot_convergence(inputs, price_paths, output_dir),
        plot_payoff_diagram(inputs, output_dir),
    ]


def main() -> None:
    args = parse_args()
    inputs = build_market_inputs(args)
    output_dir = Path(args.output_dir)

    price_paths = simulate_price_paths(inputs)
    result = price_options(inputs, price_paths)
    greeks = calculate_greeks(inputs)
    report = format_report(inputs, result, greeks)

    print(report)
    report_path = save_report(report, output_dir)
    print(f"\nSaved text report to: {report_path}")

    if not args.no_plots:
        plot_paths = generate_plots(inputs, price_paths, output_dir, args.plot_paths)
        print("Saved graphs:")
        for path in plot_paths:
            print(f"  - {path}")


if __name__ == "__main__":
    main()