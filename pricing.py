"""European calls and puts under constant volatility and continuous carry.

Prices are per share. Rates, volatility and yield are annual decimals. Importing
this module never prompts, downloads market data or changes NumPy's global RNG.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from datetime import date, timedelta
from statistics import NormalDist
from xml.etree import ElementTree

import numpy as np

BATCH = 16_384
METHODS = ("plain", "paired", "control")
Z95 = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class Contract:
    """Spot, strike, calendar days, annual volatility, continuous rate and yield."""

    spot: float
    strike: float
    days: float
    vol: float
    rate: float
    dividend: float = 0.0

    def __post_init__(self):
        """Reject invalid economic inputs and nonfinite numbers before pricing."""
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("Inputs must be finite numbers.")
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError("Spot and strike must be positive.")
        if self.days < 0 or self.vol < 0:
            raise ValueError("Days and volatility cannot be negative.")

    @property
    def years(self):
        """Return time to expiry on an ACT/365 fixed basis."""
        return self.days / 365.0

    @property
    def prepaid(self):
        """Return the spot price discounted for dividends through expiry."""
        return self.spot * math.exp(-self.dividend * self.years)

    @property
    def pv_strike(self):
        """Return the present value of the strike."""
        return self.strike * math.exp(-self.rate * self.years)


EXAMPLE = Contract(246.63, 220, 90, 0.1613, 0.0434)


def cdf(x):
    """Evaluate the normal CDF with erfc to retain small tail probabilities."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


def black_scholes(c: Contract):
    """Return a dictionary of (call, put) prices and analytical sensitivities.

    Theta is per calendar day. Vega and rho are per percentage point.
    At expiry or zero volatility only the deterministic prices are reported.
    """
    a, b = c.prepaid, c.pv_strike
    t = c.years
    width = c.vol * math.sqrt(t)
    if width == 0:
        return {"Price": (max(a - b, 0.0), max(b - a, 0.0))}

    d1 = (math.log(c.spot / c.strike) + (c.rate - c.dividend) * t) / width + width / 2
    d2 = d1 - width
    density = math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    decay = math.exp(-c.dividend * t)
    gamma = decay * density / (c.spot * width)
    vega = a * density * math.sqrt(t) / 100
    diffusion = -a * density * c.vol / (2 * math.sqrt(t))
    return {
        "Price": (a * cdf(d1) - b * cdf(d2), b * cdf(-d2) - a * cdf(-d1)),
        "Delta": (decay * cdf(d1), -decay * cdf(-d1)),
        "Gamma": (gamma, gamma),
        "Theta/day": (
            (diffusion - c.rate * b * cdf(d2) + c.dividend * a * cdf(d1)) / 365,
            (diffusion + c.rate * b * cdf(-d2) - c.dividend * a * cdf(-d1)) / 365,
        ),
        "Vega/pt": (vega, vega),
        "Rho/pt": (b * t * cdf(d2) / 100, -b * t * cdf(-d2) / 100),
    }


def implied_volatility(c: Contract, premium: float, side: str):
    """Invert a European per-share premium by bracketing and bisecting volatility."""
    if side not in ("call", "put") or c.days == 0 or not math.isfinite(premium):
        raise ValueError("Use a finite call or put premium with time remaining.")
    index = int(side == "put")
    floor = black_scholes(replace(c, vol=0))["Price"][index]
    ceiling = (c.prepaid, c.pv_strike)[index]
    if not floor <= premium < ceiling:
        raise ValueError(f"{side} premium must be in [{floor:.10g}, {ceiling:.10g}).")
    if premium == floor:
        return 0.0
    low, high = 0.0, 1.0
    while black_scholes(replace(c, vol=high))["Price"][index] < premium:
        high *= 2
        if high > 1024:
            raise ValueError("Could not bracket an implied volatility for this premium.")
    for _ in range(80):
        mid = (low + high) / 2
        if black_scholes(replace(c, vol=mid))["Price"][index] < premium:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@dataclass(frozen=True)
class Estimate:
    """A per-share estimate, independent-unit standard error and reliability flag."""

    price: float
    se: float | None
    warning: str = ""

    @property
    def interval(self):
        """Return the approximate 95% sampling interval or None for undersampled tails."""
        if self.se is None:
            return None
        return self.price - Z95 * self.se, self.price + Z95 * self.se


@dataclass(frozen=True)
class Simulation:
    """Call and put estimates plus the independent sample and pilot sizes."""

    call: Estimate
    put: Estimate
    units: int
    pilot_paths: int
    beta: float | None = None


@dataclass
class Moments:
    """Merge batch means and centered sums of squares without retaining old paths."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, sample):
        """Accumulate independent discounted observations from one vector."""
        n = len(sample)
        mean = float(sample.mean())
        shift = mean - self.mean
        self.m2 += float(np.sum((sample - mean) ** 2)) + shift**2 * self.n * n / (self.n + n)
        self.n += n
        self.mean += shift * n / self.n

    def estimate(self, hits):
        """Return an estimate, flagging unreliable intervals in rare events."""
        price = self.mean
        if not math.isfinite(price) or not math.isfinite(self.m2):
            raise ValueError("Numerical overflow in Monte Carlo. Check the input units.")
        if price < 0:
            return Estimate(price, None, "Negative sample estimate. Increase paths or use BSM.")
        if hits < 30 or self.m2 == 0:
            return Estimate(price, None, "Too few variable payoffs for a reliable interval.")
        return Estimate(price, math.sqrt(self.m2 / (self.n * (self.n - 1))))


def terminal_prices(c: Contract, z):
    """Map standard normal shocks to risk-neutral stock prices at expiration."""
    t = c.years
    drift = (c.rate - c.dividend - 0.5 * c.vol**2) * t
    with np.errstate(over="raise", invalid="raise", under="raise"):
        return c.spot * np.exp(drift + c.vol * math.sqrt(t) * z)


def _observations(c, z, paired):
    """Return discounted call, put and centered stock observations per draw or pair."""
    discount = math.exp(-c.rate * c.years)
    difference = terminal_prices(c, z) - c.strike
    call = np.maximum(difference, 0.0)
    put = np.maximum(-difference, 0.0)
    if paired:
        other = terminal_prices(c, -z) - c.strike
        call = (call + np.maximum(other, 0.0)) / 2
        put = (put + np.maximum(-other, 0.0)) / 2
    call *= discount
    put *= discount
    # The discounted stock has mean S exp(-qT). Subtract it to obtain a zero-mean control.
    return call, put, call - put - (c.prepaid - c.pv_strike)


def simulate(c: Contract, paths=100_000, seed=42, method="control") -> Simulation:
    """Price calls and puts with a fixed total path budget, including pilot samples.

    The control estimator prices the out-of-the-money leg and recovers the other
    through forward parity. Only the independent pilot determines the coefficient.
    """
    if method not in METHODS:
        raise ValueError(f"Select one of {METHODS}.")
    if not isinstance(paths, int) or paths < 100 or (method != "plain" and paths % 2):
        raise ValueError("Use at least 100 paths and an even count for paired methods.")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    if c.years == 0 or c.vol == 0:
        call, put = black_scholes(c)["Price"]
        return Simulation(Estimate(call, 0), Estimate(put, 0), 0, 0)

    rng = np.random.default_rng(seed)
    paired = method != "plain"
    units = paths // 2 if paired else paths
    pilot = 0
    beta = None
    gap = c.prepaid - c.pv_strike
    otm = 1 if gap >= 0 else 0
    if method == "control":
        pilot = min(4096, units // 10)
        units -= pilot
        draws = _observations(c, rng.standard_normal(pilot), True)
        x = draws[2] - draws[2].mean()
        y = draws[otm] - draws[otm].mean()
        denom = float(np.sum(x * x))
        # Avoid fitting the correction to just a handful of extreme pilot draws.
        beta = (
            float(np.sum(x * y)) / denom
            if denom > 0 and np.count_nonzero(draws[otm]) >= 10
            else 0.0
        )

    stats = [Moments(), Moments()]
    hits = [0, 0]
    for start in range(0, units, BATCH):
        z = rng.standard_normal(min(BATCH, units - start))
        draws = _observations(c, z, paired)
        for i in (0, 1):
            hits[i] += np.count_nonzero(draws[i])
            if beta is None:
                stats[i].update(draws[i])
        if beta is not None:
            stats[otm].update(draws[otm] - beta * draws[2])

    if beta is not None:
        leg = stats[otm].estimate(hits[otm])
        call = replace(leg, price=leg.price + max(gap, 0))
        put = replace(leg, price=leg.price + max(-gap, 0))
    else:
        call, put = [stats[i].estimate(hits[i]) for i in (0, 1)]
    return Simulation(call, put, units, 2 * pilot, beta)


# Market inputs are optional. The numerical engine and saved example work offline.
TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
TENORS = {
    "BC_1MONTH": 1 / 12,
    "BC_2MONTH": 2 / 12,
    "BC_3MONTH": 3 / 12,
    "BC_4MONTH": 4 / 12,
    "BC_6MONTH": 0.5,
    "BC_1YEAR": 1,
    "BC_2YEAR": 2,
    "BC_3YEAR": 3,
    "BC_5YEAR": 5,
    "BC_7YEAR": 7,
    "BC_10YEAR": 10,
    "BC_20YEAR": 20,
    "BC_30YEAR": 30,
}


def curve_rate(xml, as_of, days):
    """Return a dated, interpolated US Treasury par-yield proxy or None if unavailable."""
    curves = []
    for row in ElementTree.fromstring(xml).iterfind(".//{*}properties"):
        fields = {field.tag.split("}")[-1]: field.text for field in row}
        stamp = date.fromisoformat(fields["NEW_DATE"][:10])
        if not 0 <= (as_of - stamp).days <= 7:
            continue
        points = sorted(
            (term, float(fields[key]) / 100) for key, term in TENORS.items() if fields.get(key)
        )
        if (
            len(points) >= 2
            and points[0][0] <= max(days / 365, 1 / 12)
            and points[-1][0] >= days / 365
        ):
            curves.append((stamp, points))
    if not curves:
        return None
    stamp, points = max(curves)
    # Semiannual quote convention. This is a flat-rate proxy, not a zero curve.
    terms, yields = zip(*points)
    par = float(np.interp(days / 365, terms, yields))
    return 2 * math.log1p(par / 2), stamp


def treasury_rate(as_of, days):
    """Fetch a short-dated or interpolated Treasury rate no later than the stock observation."""
    import requests

    for month in sorted(
        {as_of.strftime("%Y%m"), (as_of - timedelta(days=7)).strftime("%Y%m")}, reverse=True
    ):
        try:
            response = requests.get(
                TREASURY,
                params={"data": "daily_treasury_yield_curve", "field_tdr_date_value_month": month},
                timeout=10,
            )
            response.raise_for_status()
            curve = curve_rate(response.content, as_of, days)
        except (requests.RequestException, ElementTree.ParseError, KeyError, ValueError) as exc:
            raise ValueError(
                "Could not read the Treasury curve. Supply --rate in decimals."
            ) from exc
        if curve is not None:
            return curve
    raise ValueError("No recent Treasury curve for this maturity. Supply --rate in decimals.")


def market_snapshot(ticker, lookback, vol_override=None):
    """Return the latest Yahoo close, annualized adjusted log-return volatility and date."""
    import yfinance as yf

    if not ticker or not 2 <= lookback <= 252:
        raise ValueError("Enter a symbol and a lookback from 2 to 252 trading days.")
    try:
        prices = yf.Ticker(ticker).history(period="2y", auto_adjust=False, timeout=12)
    except Exception as exc:
        raise ValueError(f"Yahoo data unavailable for {ticker}. Try --example or --spot.") from exc
    if (
        prices.empty
        or "Close" not in prices
        or not prices.index.is_monotonic_increasing
        or prices.index.has_duplicates
    ):
        raise ValueError(f"No usable Yahoo closes for {ticker}. Check the ticker or supply --spot.")
    as_of = prices.index[-1].date()
    if (date.today() - as_of).days > 7:
        raise ValueError(f"Latest close for {ticker} is stale ({as_of}). Supply --spot.")
    spot = float(prices["Close"].iloc[-1])
    if vol_override is not None:
        return spot, vol_override, as_of
    if len(prices) <= lookback or "Adj Close" not in prices:
        raise ValueError(
            f"Need {lookback + 1} adjusted closes. Supply --vol or shorten --lookback."
        )
    closes = prices["Adj Close"].tail(lookback + 1).to_numpy(dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Invalid adjusted prices. Supply --vol.")
    vol = float(np.diff(np.log(closes)).std(ddof=1) * math.sqrt(252))
    return spot, vol, as_of


def contract_from_args(args):
    """Resolve the offline example, manual inputs, or a ticker into a contract and source label."""
    if args.example:
        if any(
            value is not None
            for value in (args.strike, args.rate, args.days, args.vol, args.dividend)
        ):
            raise ValueError("The example uses fixed inputs. Use --spot to change them.")
        return EXAMPLE, "AAPL | saved example"
    if args.spot is not None:
        if None in (args.vol, args.strike, args.days, args.rate):
            raise ValueError("--spot requires --strike, --days, --vol and --rate.")
        return Contract(
            args.spot, args.strike, args.days, args.vol, args.rate, args.dividend or 0
        ), "Manual inputs"

    ticker = (
        (args.ticker if args.ticker is not None else input("Ticker (e.g. AAPL): ")).strip().upper()
    )
    spot, vol, as_of = market_snapshot(ticker, args.lookback, args.vol)
    print(f"{ticker} close on {as_of}: ${spot:,.2f}")
    strike = args.strike if args.strike is not None else float(input("Strike price: "))
    days = args.days if args.days is not None else float(input("Calendar days to expiry: "))
    label = f"{ticker} | {as_of} | " + (
        f"{args.lookback}-return historical volatility" if args.vol is None else "manual volatility"
    )
    c = Contract(spot, strike, days, vol, args.rate or 0, args.dividend or 0)
    if args.rate is None and days > 0:
        rate, stamp = treasury_rate(as_of, days)
        label += f" | Treasury proxy {stamp}"
        if days < 365 / 12:
            label += " (1-month floor)"
        c = replace(c, rate=rate)
    return c, label


def print_report(c, result, args, label):
    """Print per-share prices, estimated precision, benchmark differences and signed Greeks."""
    exact = black_scholes(c)
    print(f"\n{label}  |  European exercise  |  USD per share")
    print(
        f"Spot {c.spot:.4f}   Strike {c.strike:.4f}   Days {c.days:g}   "
        f"Vol {c.vol:.3%}   Rate {c.rate:.3%}   Dividend yield {c.dividend:.3%}"
    )
    if result.units:
        print(
            f"{args.method}   Seed {args.seed}   {args.paths:,} paths including {result.pilot_paths:,} pilot "
            f"   {result.units:,} independent observations"
        )
    else:
        print("Deterministic payoff. No simulation required.")
    print("\n             Estimate    Std error       95% sampling interval       BSM     MC - BSM")
    for name, leg, benchmark in zip(("Call", "Put"), (result.call, result.put), exact["Price"]):
        interval = leg.interval
        bounds = f"[{interval[0]:.5f}, {interval[1]:.5f}]" if interval else "unavailable"
        error = f"{leg.se:.6f}" if leg.se is not None else "n/a"
        print(
            f"{name:6} {leg.price:14.6f} {error:>12} {bounds:>27} {benchmark:10.6f} {leg.price - benchmark:+11.6f}"
        )
        if leg.warning:
            print(f"  Warning: {leg.warning} Check the analytical benchmark.")
    print("Sampling intervals cover simulation noise conditional on the inputs.")
    if result.beta is not None:
        print(f"Pilot control coefficient {result.beta:.5f}. Put-call parity is enforced.")
    elif result.units:
        gap = result.call.price - result.put.price - (c.prepaid - c.pv_strike)
        print(f"Simulated put-call parity residual {gap:+.6f}")
    if len(exact) == 1:
        print("Greeks omitted at expiry or zero volatility.")
        return
    print(f"\n{'Analytic':<12}{'Call':>12}{'Put':>12}")
    for greek, (call, put) in exact.items():
        if greek != "Price":
            print(f"{greek:<12}{call:12.6f}{put:12.6f}")
    print("Theta is per calendar day. Vega and rho are per one percentage point.")
    print(
        f"With other inputs fixed, a $1 rise in the stock changes the call by about "
        f"{exact['Delta'][0]:+.3f} and the put by {exact['Delta'][1]:+.3f}."
    )


def main(argv=None):
    """Parse optional CLI arguments and run a single valuation, prompting if no inputs are given."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--example", action="store_true", help="Reproduce the README example offline"
    )
    source.add_argument("--ticker", help="US stock symbol for Yahoo Finance")
    source.add_argument("--spot", type=float, help="Manual USD stock price for offline pricing")
    parser.add_argument("--strike", type=float)
    parser.add_argument("--days", type=float, help="Calendar days until expiry")
    parser.add_argument("--rate", type=float, help="Continuous annual rate, e.g. 0.04")
    parser.add_argument("--vol", type=float, help="Annual volatility, e.g. 0.2")
    parser.add_argument("--dividend", type=float, help="Continuous annual yield, default 0")
    parser.add_argument(
        "--lookback", type=int, default=20, help="Historical return count for ticker mode"
    )
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--method", choices=METHODS, default="control")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--premium", type=float, help="Optional premium per share for implied volatility"
    )
    parser.add_argument("--side", choices=("call", "put"), default="call", help="Side of --premium")
    args = parser.parse_args(argv)
    try:
        c, label = contract_from_args(args)
        iv = implied_volatility(c, args.premium, args.side) if args.premium is not None else None
        result = simulate(c, args.paths, args.seed, args.method)
        print_report(c, result, args, label)
        if iv is not None:
            print(f"Implied volatility for the supplied {args.side} premium: {iv:.4%}")
    except (ValueError, ArithmeticError, EOFError, ImportError) as exc:
        parser.exit(2, f"Pricing error: {exc}\n")


if __name__ == "__main__":
    main()
