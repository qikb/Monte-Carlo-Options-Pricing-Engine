"""
Monte Carlo Options Pricing Engine
==================================

A framework for pricing equity options by risk-neutral Monte Carlo simulation of
Geometric Brownian Motion (GBM). The accompanying report (README) documents the
theory, methodology, and an empirical validation study.

The module provides, in addition to the canonical estimator:

1.  Error quantification   - every estimate is returned with a standard error and
                             a 95% confidence interval, since a Monte Carlo price
                             is a statistical estimate and should be reported as
                             such.
2.  Variance reduction     - antithetic variates and a control variate (the
                             discounted terminal price, whose expectation equals
                             the spot exactly), which reduce the estimator
                             variance for a fixed number of paths.
3.  Analytical benchmark   - closed-form Black-Scholes prices and Greeks against
                             which the simulator is validated for vanilla European
                             contracts.
4.  Path-dependent payoffs - Asian (arithmetic-average) and barrier options,
                             which lack an elementary closed form and motivate the
                             use of simulation.
5.  Monte Carlo Greeks     - finite-difference (bump-and-revalue) sensitivities
                             computed with common random numbers, compared with
                             the Black-Scholes closed form.
6.  Data acquisition       - retrieval of the spot, the historical volatility, and
                             the risk-free rate from Yahoo Finance, with a
                             deterministic synthetic fallback for offline use.

Theory
------
Under the risk-neutral measure Q the underlying price solves the SDE

        dS_t = r S_t dt + sigma S_t dW_t,

whose exact solution at horizon t is the lognormal random variable

        S_t = S_0 * exp( (r - 0.5 * sigma^2) t + sigma * W_t ),   W_t ~ N(0, t).

By risk-neutral valuation the option price is the discounted expectation of its
payoff,

        V = e^{-rT} * E^Q[ payoff(path) ],

which Monte Carlo estimates by averaging the discounted payoff over simulated
paths. See the README for derivations and references.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Standard normal helpers (kept dependency-light: no scipy required)
# ---------------------------------------------------------------------------
_NORM = NormalDist()


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function N(x)."""
    return _NORM.cdf(x)


def norm_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    return _NORM.pdf(x)


# ---------------------------------------------------------------------------
# Market data and contract containers
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    """A snapshot of the market inputs needed to price an option.

    Attributes
    ----------
    ticker : str
        The underlying symbol.
    spot : float
        Current price of the underlying, S_0.
    sigma : float
        Annualised volatility (decimal, e.g. 0.25 for 25%).
    rate : float
        Continuously-compounded risk-free rate (decimal).
    history : np.ndarray | None
        Optional array of historical closing prices (oldest -> newest), used
        only for plotting and volatility diagnostics.
    source : str
        Where the data came from ("yfinance" or "synthetic").
    """

    ticker: str
    spot: float
    sigma: float
    rate: float
    history: np.ndarray | None = None
    source: str = "synthetic"


@dataclass
class OptionContract:
    """Definition of the option to be priced."""

    strike: float
    maturity: float  # time to expiry in YEARS
    option_type: str = "call"  # "call" or "put"

    def payoff(self, terminal_price: np.ndarray) -> np.ndarray:
        """Vanilla European payoff evaluated on an array of terminal prices."""
        if self.option_type == "call":
            return np.maximum(terminal_price - self.strike, 0.0)
        return np.maximum(self.strike - terminal_price, 0.0)


@dataclass
class MCResult:
    """The output of a Monte Carlo pricing run, with its error bars."""

    price: float
    std_error: float
    n_paths: int
    method: str = "standard"
    extra: dict = field(default_factory=dict)

    @property
    def ci95(self) -> tuple[float, float]:
        """95% confidence interval for the price estimate."""
        half = 1.959963985 * self.std_error
        return (self.price - half, self.price + half)

    def __str__(self) -> str:
        lo, hi = self.ci95
        return (
            f"{self.price:10.4f}  (+/- {self.std_error:.4f} s.e., "
            f"95% CI [{lo:.4f}, {hi:.4f}], {self.method})"
        )


# ---------------------------------------------------------------------------
# Closed-form Black-Scholes benchmark
# ---------------------------------------------------------------------------
class BlackScholes:
    """Closed-form Black-Scholes-Merton prices and Greeks for European options.

    This is the analytical "ground truth" we validate the Monte Carlo engine
    against for vanilla options.
    """

    def __init__(self, spot: float, strike: float, rate: float, sigma: float, maturity: float):
        self.S = spot
        self.K = strike
        self.r = rate
        self.sigma = sigma
        self.T = maturity
        self._d1 = (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (
            self.sigma * np.sqrt(self.T)
        )
        self._d2 = self._d1 - self.sigma * np.sqrt(self.T)

    @property
    def d1(self) -> float:
        return self._d1

    @property
    def d2(self) -> float:
        return self._d2

    def price(self, option_type: str = "call") -> float:
        if option_type == "call":
            return self.S * norm_cdf(self._d1) - self.K * np.exp(-self.r * self.T) * norm_cdf(self._d2)
        return self.K * np.exp(-self.r * self.T) * norm_cdf(-self._d2) - self.S * norm_cdf(-self._d1)

    def delta(self, option_type: str = "call") -> float:
        if option_type == "call":
            return norm_cdf(self._d1)
        return norm_cdf(self._d1) - 1.0

    def gamma(self) -> float:
        return norm_pdf(self._d1) / (self.S * self.sigma * np.sqrt(self.T))

    def vega(self) -> float:
        """Sensitivity to a 1 percentage-point change in volatility."""
        return self.S * norm_pdf(self._d1) * np.sqrt(self.T) * 0.01

    def theta(self, option_type: str = "call") -> float:
        """Time decay per calendar day."""
        term1 = -(self.S * norm_pdf(self._d1) * self.sigma) / (2 * np.sqrt(self.T))
        if option_type == "call":
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm_cdf(self._d2)
        else:
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm_cdf(-self._d2)
        return (term1 + term2) / 365.0

    def rho(self, option_type: str = "call") -> float:
        """Sensitivity to a 1 percentage-point change in the rate."""
        if option_type == "call":
            return self.K * self.T * np.exp(-self.r * self.T) * norm_cdf(self._d2) * 0.01
        return -self.K * self.T * np.exp(-self.r * self.T) * norm_cdf(-self._d2) * 0.01


# ---------------------------------------------------------------------------
# The Monte Carlo engine
# ---------------------------------------------------------------------------
class MonteCarloEngine:
    """Risk-neutral Monte Carlo pricer for vanilla and exotic options."""

    def __init__(self, market: MarketData, seed: int | None = 42):
        self.market = market
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    # -- low level path generation -----------------------------------------
    def _drift_diffusion(self, dt: float) -> tuple[float, float]:
        r, sigma = self.market.rate, self.market.sigma
        drift = (r - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt)
        return drift, diffusion

    def simulate_terminal(
        self,
        n_paths: int,
        maturity: float,
        antithetic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample terminal prices S_T directly (exact for GBM, one draw/path).

        This is the fast path for European options: because GBM has a known
        lognormal terminal distribution we do not need to step through time.
        """
        rng = rng or self._rng
        drift, diffusion = self._drift_diffusion(maturity)
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal(half)
            z = np.concatenate([z, -z])  # mirror the draws
        else:
            z = rng.standard_normal(n_paths)
        return self.market.spot * np.exp(drift + diffusion * z)

    def simulate_paths(
        self,
        n_paths: int,
        n_steps: int,
        maturity: float,
        antithetic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Simulate full price paths, returned as an (n_paths, n_steps+1) array.

        Needed for path-dependent payoffs (Asian, barrier) and for plotting.
        Column 0 is the spot price; column n_steps is the terminal price.
        """
        rng = rng or self._rng
        dt = maturity / n_steps
        drift, diffusion = self._drift_diffusion(dt)
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal((half, n_steps))
            z = np.concatenate([z, -z], axis=0)
        else:
            z = rng.standard_normal((n_paths, n_steps))
        log_increments = drift + diffusion * z
        log_paths = np.cumsum(log_increments, axis=1)
        paths = self.market.spot * np.exp(log_paths)
        # prepend the spot price as the t=0 column
        return np.column_stack([np.full(paths.shape[0], self.market.spot), paths])

    # -- European pricing with optional variance reduction -----------------
    def price_european(
        self,
        contract: OptionContract,
        n_paths: int = 100_000,
        method: str = "standard",
        rng: np.random.Generator | None = None,
    ) -> MCResult:
        """Price a European option.

        method
        ------
        "standard"   : plain Monte Carlo.
        "antithetic" : antithetic variates (mirror each normal draw).
        "control"    : control variate using the discounted terminal price,
                       whose expectation E[e^{-rT} S_T] = S_0 is known exactly.
        """
        rng = rng or self._rng
        r, T = self.market.rate, contract.maturity
        discount = np.exp(-r * T)

        antithetic = method == "antithetic"
        s_t = self.simulate_terminal(n_paths, T, antithetic=antithetic, rng=rng)
        discounted_payoff = discount * contract.payoff(s_t)

        if method == "control":
            # Control variate X = discounted terminal price, E[X] = S_0.
            x = discount * s_t
            ex = self.market.spot
            cov = np.cov(discounted_payoff, x, ddof=1)
            beta = cov[0, 1] / cov[1, 1]
            controlled = discounted_payoff - beta * (x - ex)
            price = controlled.mean()
            std_error = controlled.std(ddof=1) / np.sqrt(len(controlled))
            return MCResult(price, std_error, n_paths, method="control", extra={"beta": beta})

        price = discounted_payoff.mean()
        std_error = discounted_payoff.std(ddof=1) / np.sqrt(n_paths)
        return MCResult(price, std_error, n_paths, method=method)

    # -- Exotic payoffs ----------------------------------------------------
    def price_asian(
        self,
        contract: OptionContract,
        n_paths: int = 100_000,
        n_steps: int = 252,
        antithetic: bool = True,
        rng: np.random.Generator | None = None,
    ) -> MCResult:
        """Arithmetic-average-price Asian option.

        The payoff depends on the average price over the life of the option,
        which smooths out terminal spikes and has no simple closed form -- a
        natural fit for Monte Carlo.
        """
        rng = rng or self._rng
        r, T = self.market.rate, contract.maturity
        discount = np.exp(-r * T)
        paths = self.simulate_paths(n_paths, n_steps, T, antithetic=antithetic, rng=rng)
        average_price = paths[:, 1:].mean(axis=1)  # exclude t=0 spot from the average
        if contract.option_type == "call":
            payoff = np.maximum(average_price - contract.strike, 0.0)
        else:
            payoff = np.maximum(contract.strike - average_price, 0.0)
        discounted = discount * payoff
        return MCResult(
            discounted.mean(),
            discounted.std(ddof=1) / np.sqrt(n_paths),
            n_paths,
            method=f"asian-{'antithetic' if antithetic else 'standard'}",
        )

    def price_barrier(
        self,
        contract: OptionContract,
        barrier: float,
        barrier_type: str = "up-and-out",
        n_paths: int = 100_000,
        n_steps: int = 252,
        antithetic: bool = True,
        rng: np.random.Generator | None = None,
    ) -> MCResult:
        """Knock-in / knock-out barrier option (discretely monitored).

        Example: an "up-and-out" call behaves like a vanilla call unless the
        price ever touches the barrier, in which case it expires worthless.
        Barriers make options cheaper (you give up some upside), which is why
        they are popular in structured products.
        """
        rng = rng or self._rng
        r, T = self.market.rate, contract.maturity
        discount = np.exp(-r * T)
        paths = self.simulate_paths(n_paths, n_steps, T, antithetic=antithetic, rng=rng)
        terminal = paths[:, -1]
        path_max = paths.max(axis=1)
        path_min = paths.min(axis=1)

        if contract.option_type == "call":
            vanilla = np.maximum(terminal - contract.strike, 0.0)
        else:
            vanilla = np.maximum(contract.strike - terminal, 0.0)

        if barrier_type == "up-and-out":
            alive = path_max < barrier
        elif barrier_type == "up-and-in":
            alive = path_max >= barrier
        elif barrier_type == "down-and-out":
            alive = path_min > barrier
        elif barrier_type == "down-and-in":
            alive = path_min <= barrier
        else:
            raise ValueError(f"Unknown barrier_type: {barrier_type}")

        payoff = vanilla * alive
        discounted = discount * payoff
        return MCResult(
            discounted.mean(),
            discounted.std(ddof=1) / np.sqrt(n_paths),
            n_paths,
            method=f"barrier-{barrier_type}",
            extra={"barrier": barrier, "knock_prob": float(1 - alive.mean())},
        )

    # -- Monte Carlo Greeks (finite difference, common random numbers) -----
    def greeks_fd(
        self,
        contract: OptionContract,
        n_paths: int = 200_000,
        bump: float = 0.01,
    ) -> dict[str, float]:
        """Estimate Delta, Gamma and Vega by bump-and-revalue.

        Common random numbers (the same seed for every bumped scenario) make
        the differenced estimates dramatically less noisy, because the random
        shocks cancel in the numerator.
        """
        S0 = self.market.spot
        sigma0 = self.market.sigma
        hS = bump * S0
        hV = bump  # absolute vol bump (e.g. 0.01 = 1 vol point)

        def price_with(spot: float, sigma: float) -> float:
            mkt = MarketData(self.market.ticker, spot, sigma, self.market.rate)
            engine = MonteCarloEngine(mkt, seed=self.seed)  # same seed -> CRN
            return engine.price_european(contract, n_paths=n_paths).price

        base = price_with(S0, sigma0)
        up = price_with(S0 + hS, sigma0)
        down = price_with(S0 - hS, sigma0)
        vega_up = price_with(S0, sigma0 + hV)

        delta = (up - down) / (2 * hS)
        gamma = (up - 2 * base + down) / (hS**2)
        vega = (vega_up - base) / hV * 0.01  # per 1 percentage point of vol
        return {"delta": delta, "gamma": gamma, "vega": vega, "price": base}

    # -- Convergence diagnostics -------------------------------------------
    def convergence(
        self,
        contract: OptionContract,
        max_paths: int = 200_000,
        n_points: int = 60,
        method: str = "standard",
    ) -> dict[str, np.ndarray]:
        """Trace how the estimate and its error evolve as paths accumulate.

        Returns the running price estimate and a +/- 1.96 standard-error band
        on a logarithmically-spaced grid of sample sizes. Supports "standard",
        "antithetic" and "control" so the figure can show how variance
        reduction tightens the band for the same number of paths.
        """
        rng = np.random.default_rng(self.seed)
        r, T = self.market.rate, contract.maturity
        discount = np.exp(-r * T)
        antithetic = method == "antithetic"
        s_t = self.simulate_terminal(max_paths, T, antithetic=antithetic, rng=rng)
        y = discount * contract.payoff(s_t)  # discounted payoff
        n = np.arange(1, max_paths + 1)

        if method == "control":
            # Running control-variate estimator using cumulative sums.
            x = discount * s_t            # control, with known mean E[x] = spot
            ex = self.market.spot
            sy, sx = np.cumsum(y), np.cumsum(x)
            syy, sxx, sxy = np.cumsum(y * y), np.cumsum(x * x), np.cumsum(x * y)
            mean_y, mean_x = sy / n, sx / n
            # sample (co)variances; guard the first element (n=1)
            denom = np.maximum(n - 1, 1)
            var_y = (syy - n * mean_y**2) / denom
            var_x = np.maximum((sxx - n * mean_x**2) / denom, 1e-12)
            cov_xy = (sxy - n * mean_x * mean_y) / denom
            beta = cov_xy / var_x
            running_mean = mean_y - beta * (mean_x - ex)
            controlled_var = np.maximum(var_y - cov_xy**2 / var_x, 0.0)
            running_se = np.sqrt(controlled_var / n)
        else:
            running_mean = np.cumsum(y) / n
            running_sq = np.cumsum(y**2) / n
            running_var = np.maximum(running_sq - running_mean**2, 0.0)
            running_se = np.sqrt(running_var / n)

        grid = np.unique(np.logspace(2, np.log10(max_paths), n_points).astype(int))
        idx = grid - 1
        return {
            "n": grid,
            "price": running_mean[idx],
            "std_error": running_se[idx],
        }


# ---------------------------------------------------------------------------
# Market data acquisition
# ---------------------------------------------------------------------------
def annualised_log_vol(prices: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualised volatility from the standard deviation of daily log returns."""
    log_returns = np.diff(np.log(prices))
    return float(np.std(log_returns, ddof=1) * np.sqrt(periods_per_year))


def fetch_market_data(ticker: str, period: str = "1y") -> MarketData:
    """Pull spot, historical volatility and the risk-free rate from Yahoo Finance.

    Falls back to a deterministic synthetic snapshot if the network or the
    yfinance package is unavailable, so the engine always runs.
    """
    try:
        import yfinance as yf

        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist.empty:
            raise RuntimeError("no price history returned")
        closes = hist["Close"].to_numpy()
        spot = float(round(closes[-1], 2))
        sigma = round(annualised_log_vol(closes), 4)

        # 10-year Treasury yield as the risk-free proxy. Yahoo quotes ^TNX as a
        # percentage (e.g. 4.34); some feeds use yield x 10 (e.g. 43.4), so we
        # normalise defensively.
        tnx = yf.Ticker("^TNX")
        raw = float(tnx.history(period="5d")["Close"].iloc[-1])
        rate = round(raw / 1000.0 if raw > 20 else raw / 100.0, 4)

        return MarketData(ticker, spot, sigma, rate, history=closes, source="yfinance")
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"  [warning] live data unavailable ({exc}); using synthetic snapshot.")
        rng = np.random.default_rng(7)
        # Build a plausible synthetic 1y history via GBM so plots still work.
        n = 252
        mu, sig = 0.08, 0.25
        shocks = rng.standard_normal(n) * sig / np.sqrt(252) + (mu - 0.5 * sig**2) / 252
        closes = 250.0 * np.exp(np.cumsum(shocks))
        return MarketData(
            ticker,
            float(round(closes[-1], 2)),
            round(annualised_log_vol(closes), 4),
            0.0434,
            history=closes,
            source="synthetic",
        )


# ---------------------------------------------------------------------------
# Pretty console report
# ---------------------------------------------------------------------------
def run_report(market: MarketData, contract: OptionContract, n_paths: int = 100_000) -> None:
    """Print a full pricing + Greeks + variance-reduction report to stdout."""
    engine = MonteCarloEngine(market, seed=42)
    bs = BlackScholes(market.spot, contract.strike, market.rate, market.sigma, contract.maturity)

    width = 64
    print("=" * width)
    print(f"  MONTE CARLO OPTIONS PRICING ENGINE  -  {market.ticker}")
    print("=" * width)
    print(f"  Data source            : {market.source}")
    print(f"  Spot price        (S)  : ${market.spot:,.2f}")
    print(f"  Strike price      (K)  : ${contract.strike:,.2f}")
    print(f"  Time to expiry    (T)  : {contract.maturity * 365:.0f} days "
          f"({contract.maturity:.4f} yr)")
    print(f"  Risk-free rate    (r)  : {market.rate * 100:.2f}%")
    print(f"  Volatility    (sigma)  : {market.sigma * 100:.2f}%")
    print(f"  Simulated paths        : {n_paths:,}")
    moneyness = "ATM"
    if contract.strike < market.spot * 0.99:
        moneyness = "ITM call / OTM put"
    elif contract.strike > market.spot * 1.01:
        moneyness = "OTM call / ITM put"
    print(f"  Moneyness              : {moneyness}")

    # ---- Vanilla European prices: MC vs Black-Scholes --------------------
    print("\n" + "-" * width)
    print("  EUROPEAN PRICE  -  Monte Carlo vs Black-Scholes")
    print("-" * width)
    for opt in ("call", "put"):
        c = OptionContract(contract.strike, contract.maturity, opt)
        mc = engine.price_european(c, n_paths=n_paths, method="control")
        bs_price = bs.price(opt)
        lo, hi = mc.ci95
        err = mc.price - bs_price
        print(f"  {opt.upper():4} | MC {mc.price:8.4f}  95% CI [{lo:7.4f}, {hi:7.4f}]"
              f"  | BS {bs_price:8.4f}  | diff {err:+.4f}")

    # ---- Variance reduction comparison -----------------------------------
    print("\n" + "-" * width)
    print("  VARIANCE REDUCTION  (call, standard error per method)")
    print("-" * width)
    for method in ("standard", "antithetic", "control"):
        res = engine.price_european(contract, n_paths=n_paths, method=method)
        print(f"  {method:11} : price {res.price:8.4f}   s.e. {res.std_error:.5f}")

    # ---- Greeks: closed form vs Monte Carlo ------------------------------
    print("\n" + "-" * width)
    print("  GREEKS  -  Black-Scholes (closed form) vs Monte Carlo (bump)")
    print("-" * width)
    mc_g = engine.greeks_fd(contract, n_paths=200_000)
    print(f"  {'Greek':<8}{'BS (' + contract.option_type + ')':>14}{'Monte Carlo':>16}")
    print(f"  {'Delta':<8}{bs.delta(contract.option_type):>14.4f}{mc_g['delta']:>16.4f}")
    print(f"  {'Gamma':<8}{bs.gamma():>14.4f}{mc_g['gamma']:>16.4f}")
    print(f"  {'Vega':<8}{bs.vega():>14.4f}{mc_g['vega']:>16.4f}")
    print(f"  {'Theta':<8}{bs.theta(contract.option_type):>14.4f}{'(closed form)':>16}")
    print(f"  {'Rho':<8}{bs.rho(contract.option_type):>14.4f}{'(closed form)':>16}")

    # ---- Exotic payoffs ---------------------------------------------------
    print("\n" + "-" * width)
    print("  EXOTIC OPTIONS  (priced by Monte Carlo - no simple closed form)")
    print("-" * width)
    asian = engine.price_asian(contract, n_paths=80_000, n_steps=126)
    barrier_level = round(market.spot * 1.20, 2)
    barrier = engine.price_barrier(
        contract, barrier=barrier_level, barrier_type="up-and-out",
        n_paths=80_000, n_steps=126,
    )
    euro_ref = engine.price_european(contract, n_paths=80_000, method="control").price
    print(f"  Vanilla European {contract.option_type:<4}        : ${euro_ref:8.4f}")
    print(f"  Asian (avg price) {contract.option_type:<4}       : ${asian.price:8.4f}"
          f"   (+/- {asian.std_error:.4f})")
    print(f"  Up-and-out {contract.option_type:<4} @ ${barrier_level:<7.2f}  : ${barrier.price:8.4f}"
          f"   (knock-out prob {barrier.extra['knock_prob'] * 100:.1f}%)")
    print("=" * width)


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Monte Carlo options pricing engine with variance reduction, "
        "exotic payoffs and Monte Carlo Greeks.",
    )
    p.add_argument("ticker", nargs="?", default="AAPL", help="Underlying ticker (default AAPL)")
    p.add_argument("--strike", type=float, default=None,
                   help="Strike price (default: at-the-money, rounded spot)")
    p.add_argument("--days", type=float, default=90, help="Days to expiry (default 90)")
    p.add_argument("--type", choices=["call", "put"], default="call", help="Option type")
    p.add_argument("--paths", type=int, default=100_000, help="Number of simulated paths")
    p.add_argument("--offline", action="store_true", help="Skip live data, use synthetic snapshot")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    market = _synthetic(args.ticker) if args.offline else fetch_market_data(args.ticker)
    strike = args.strike if args.strike is not None else round(market.spot)
    contract = OptionContract(strike, args.days / 365.0, args.type)
    run_report(market, contract, n_paths=args.paths)


def _synthetic(ticker: str) -> MarketData:
    """Force the synthetic data path (used by --offline)."""
    rng = np.random.default_rng(7)
    n, mu, sig = 252, 0.08, 0.25
    shocks = rng.standard_normal(n) * sig / np.sqrt(252) + (mu - 0.5 * sig**2) / 252
    closes = 250.0 * np.exp(np.cumsum(shocks))
    return MarketData(
        ticker, float(round(closes[-1], 2)), round(annualised_log_vol(closes), 4),
        0.0434, history=closes, source="synthetic",
    )


if __name__ == "__main__":
    main()
