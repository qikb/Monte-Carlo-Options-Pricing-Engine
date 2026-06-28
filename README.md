# A Monte Carlo Framework for Pricing Equity Options under Geometric Brownian Motion

**A technical report on the design, validation, and empirical behaviour of a risk-neutral simulation pricer.**

`Python` · `NumPy` · `Matplotlib` · `yfinance`

---

## Abstract

This report documents the design and validation of a Monte Carlo framework for
pricing equity options. The pricer estimates the value of an option as the
discounted expectation of its payoff under the risk-neutral measure, where the
underlying asset is modelled by Geometric Brownian Motion (GBM). Beyond the
canonical estimator, the implementation incorporates two variance-reduction
techniques (antithetic variates and a control variate), reports the sampling
error and a 95% confidence interval for every estimate, and is validated against
the closed-form Black–Scholes solution for vanilla European contracts. The
framework is then applied to path-dependent instruments — arithmetic-average
(Asian) and barrier options — for which no elementary closed form exists, and the
option sensitivities (the *Greeks*) are estimated both analytically and by a
finite-difference Monte Carlo scheme. An empirical study on a live market
snapshot of Apple Inc. (AAPL) demonstrates that the simulated prices agree with
the analytical benchmark to within Monte Carlo error, that the control variate
reduces the estimator variance by roughly a factor of four, and that the
simulated Greeks reproduce their closed-form counterparts. All numerical results
and figures are reproducible from the accompanying source.

**Keywords:** option pricing, Monte Carlo simulation, risk-neutral valuation,
variance reduction, Black–Scholes, Greeks.

---

## Contents

1. [Introduction](#1-introduction)
2. [Theoretical framework](#2-theoretical-framework)
3. [Methodology and implementation](#3-methodology-and-implementation)
4. [Numerical results](#4-numerical-results)
5. [Discussion](#5-discussion)
6. [Limitations](#6-limitations)
7. [Conclusion and future work](#7-conclusion-and-future-work)
8. [References](#8-references)
9. [Appendix A — Reproducibility](#appendix-a--reproducibility)

---

## 1. Introduction

The valuation of financial derivatives is a central problem in quantitative
finance. For a European option written on a single equity, the seminal work of
Black, Scholes, and Merton (1973) provides a closed-form solution under a set of
idealised assumptions. In practice, however, many contracts of interest possess
*path-dependent* payoffs — their value depends on the entire trajectory of the
underlying price rather than on its terminal value alone — and for these no
tractable analytical formula is generally available.

Monte Carlo simulation offers a general-purpose alternative. By the risk-neutral
valuation principle, the price of a derivative equals the discounted expectation
of its payoff under an equivalent martingale measure; Monte Carlo estimates this
expectation by averaging the payoff over a large number of simulated price paths.
The method is attractive precisely because of its generality: any payoff that can
be evaluated along a simulated path can be priced, irrespective of its
complexity. Its principal drawback is statistical: the estimator is random, and
its error decays only as $\mathcal{O}(N^{-1/2})$ in the number of paths $N$.

This report has three objectives. First, to formulate the pricing problem and the
estimators precisely (Section 2). Second, to describe an implementation that is
both correct and statistically disciplined — reporting error bars, employing
variance reduction, and validating against a known benchmark (Section 3). Third,
to study the method empirically on real market data and to interpret the
resulting figures (Section 4).

---

## 2. Theoretical framework

### 2.1 Notation

| Symbol | Meaning |
|---|---|
| $S_t$ | price of the underlying asset at time $t$ |
| $S_0$ | current (spot) price |
| $K$ | strike price |
| $T$ | time to maturity (in years) |
| $r$ | continuously compounded risk-free rate |
| $\sigma$ | annualised volatility of returns |
| $W_t$ | standard Brownian motion under the risk-neutral measure $\mathbb{Q}$ |
| $V$ | value of the option |
| $N$ | number of simulated paths |

### 2.2 Risk-neutral valuation

Under the no-arbitrage assumption and market completeness, there exists a unique
equivalent martingale ("risk-neutral") measure $\mathbb{Q}$ under which the price
of any attainable contingent claim equals the expectation of its discounted
payoff. For an option with payoff $\Phi(\cdot)$ and maturity $T$,

```math
V = e^{-rT} \, \mathbb{E}^{\mathbb{Q}} \left[ \Phi\big( \lbrace S_t \rbrace_{0 \le t \le T} \big) \right].
```

The discount factor $e^{-rT}$ converts the expected future payoff into present
value at the risk-free rate. The defining feature of $\mathbb{Q}$ is that the
discounted asset price is a martingale, which forces the asset to drift at the
risk-free rate $r$ rather than at its real-world expected return.

### 2.3 The asset price model

The underlying is assumed to follow Geometric Brownian Motion, the canonical
continuous-time model of an equity price. Under $\mathbb{Q}$ it satisfies the
stochastic differential equation

```math
dS_t = r \, S_t \, dt + \sigma \, S_t \, dW_t .
```

An application of Itô's lemma yields the exact solution

```math
S_T = S_0 \exp\left[ \Big( r - \tfrac{1}{2}\sigma^2 \Big) T + \sigma \sqrt{T} \, Z \right],
\qquad Z \sim \mathcal{N}(0,1).
```

Two consequences are central to what follows. First, the terminal price is
*lognormally* distributed, so its density is positively skewed: the asset cannot
become negative, but is unbounded above. Second, because the solution is exact,
the terminal price of a European option can be sampled in a single draw without
discretising the path — only genuinely path-dependent payoffs require simulating
the full trajectory.

### 2.4 The Black–Scholes benchmark

For a vanilla European option the expectation in Section 2.2 admits the
closed-form Black–Scholes solution. With

```math
d_1 = \frac{\ln(S_0/K) + (r + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},
\qquad d_2 = d_1 - \sigma\sqrt{T},
```

the call and put prices are

```math
C = S_0 \, \Phi(d_1) - K e^{-rT} \Phi(d_2), \qquad
P = K e^{-rT} \Phi(-d_2) - S_0 \, \Phi(-d_1),
```

where $\Phi$ denotes the standard normal cumulative distribution function. This
solution serves as the analytical *ground truth* against which the Monte Carlo
estimator is validated in Section 4.2.

### 2.5 The Monte Carlo estimator and its variance

Let $Y_i = e^{-rT} \Phi(S_T^{(i)})$ be the discounted payoff of the $i$-th
simulated path. The crude Monte Carlo estimator and its standard error are

```math
\hat{V}_N = \frac{1}{N}\sum_{i=1}^{N} Y_i,
\qquad
\widehat{\mathrm{se}}(\hat{V}_N) = \frac{s_Y}{\sqrt{N}},
```

where $s_Y$ is the sample standard deviation of the $Y_i$. The estimator is
unbiased and, by the Central Limit Theorem, approximately normal for large $N$,
which justifies the reported 95% confidence interval
$\hat{V}_N \pm 1.96 \widehat{\mathrm{se}}$. Crucially, the error decays as
$N^{-1/2}$; obtaining one additional digit of accuracy therefore requires roughly
one hundred times as many paths. This slow convergence motivates variance
reduction.

### 2.6 Variance reduction

Two standard techniques are implemented.

**Antithetic variates.** For each standard normal draw $Z$, the mirror draw $-Z$
is also used. Because the two payoffs are negatively correlated, the variance of
their average is lower than that of two independent samples, at no additional
simulation cost.

**Control variates.** Let $X$ be a quantity correlated with the payoff whose
expectation is known exactly. The estimator

```math
\hat{V}^{\mathrm{cv}} = \overline{Y} - \beta \big( \overline{X} - \mathbb{E}[X] \big),
\qquad
\beta = \frac{\mathrm{Cov}(Y, X)}{\mathrm{Var}(X)},
```

is unbiased for any $\beta$ and attains minimum variance at the value above. Here
$X$ is taken to be the discounted terminal price, for which the martingale
property gives the exact mean $\mathbb{E}[e^{-rT}S_T] = S_0$.

### 2.7 Sensitivities (the Greeks)

The Greeks quantify the sensitivity of the option value to its inputs and are
indispensable for hedging. The first- and second-order sensitivities to the
underlying price are

```math
\Delta = \frac{\partial V}{\partial S}, \qquad
\Gamma = \frac{\partial^2 V}{\partial S^2},
```

while $\nu = \partial V/\partial\sigma$ (Vega), $\Theta = \partial V/\partial t$,
and $\rho = \partial V/\partial r$ measure sensitivity to volatility, the passage
of time, and the interest rate, respectively. For vanilla options these are known
in closed form; in general they may be estimated by finite differences
("bump-and-revalue"), as described in Section 3.3.

---

## 3. Methodology and implementation

### 3.1 Software architecture

The framework is organised into two modules. `monte_carlo_engine.py` contains the
pricing logic and `generate_figures.py` produces the empirical figures. The engine
comprises the following components:

| Component | Responsibility |
|---|---|
| `MarketData`, `OptionContract` | immutable containers for market inputs and contract terms |
| `BlackScholes` | closed-form prices and Greeks (the analytical benchmark) |
| `MonteCarloEngine` | path generation, European/Asian/barrier pricing, variance reduction, finite-difference Greeks, and convergence diagnostics |
| `fetch_market_data` | retrieval of live market inputs, with a deterministic synthetic fallback |

### 3.2 Data

Market inputs are obtained from Yahoo Finance via the `yfinance` library. The spot
price is the most recent close; the volatility $\sigma$ is estimated as the
annualised sample standard deviation of daily log-returns over the trailing year,
$\hat{\sigma} = \mathrm{sd}(\Delta \ln S)\sqrt{252}$; and the risk-free rate is
proxied by the yield on the 10-year U.S. Treasury note. Should the data source be
unavailable, the engine substitutes a deterministic GBM-generated series so that
all routines remain executable offline.

### 3.3 Estimators and error quantification

European contracts are priced by exact terminal sampling (Section 2.3); Asian and
barrier contracts require the full path and are simulated on a daily grid. Every
price is returned together with its standard error and 95% confidence interval.
The Greeks are estimated by central finite differences using **common random
numbers** — the same random seed is reused across the bumped scenarios so that the
stochastic noise cancels in the difference, dramatically reducing the variance of
the sensitivity estimates. For example, Delta is approximated by

```math
\hat{\Delta} \approx \frac{\hat{V}(S_0 + h) - \hat{V}(S_0 - h)}{2h}.
```

All stochastic routines are seeded, rendering every reported figure exactly
reproducible.

---

## 4. Numerical results

### 4.1 Experimental setup

The framework is exercised on a live market snapshot of Apple Inc. (AAPL) taken in
late June 2026. The estimated parameters are a spot price $S_0$ of <span>$</span>283.78,
an annualised volatility $\sigma$ of 23.68%, and a risk-free rate $r$ of 4.37%. The
reference contract is a 90-day European call struck at $K$ = <span>$</span>290 — that is,
slightly out-of-the-money. The complete console report produced by the engine is
reproduced below.

```
================================================================
  MONTE CARLO OPTIONS PRICING ENGINE  -  AAPL
================================================================
  Data source            : yfinance
  Spot price        (S)  : $283.78
  Strike price      (K)  : $290.00
  Time to expiry    (T)  : 90 days (0.2466 yr)
  Risk-free rate    (r)  : 4.37%
  Volatility    (sigma)  : 23.68%
  Simulated paths        : 100,000
  Moneyness              : OTM call / ITM put

----------------------------------------------------------------
  EUROPEAN PRICE  -  Monte Carlo vs Black-Scholes
----------------------------------------------------------------
  CALL | MC  11.9214  95% CI [11.8584, 11.9844]  | BS  11.8789  | diff +0.0425
  PUT  | MC  15.0143  95% CI [14.9514, 15.0772]  | BS  14.9908  | diff +0.0235

----------------------------------------------------------------
  VARIANCE REDUCTION  (call, standard error per method)
----------------------------------------------------------------
  standard    : price  11.8557   s.e. 0.06277
  antithetic  : price  11.8682   s.e. 0.06258
  control     : price  11.9017   s.e. 0.03202

----------------------------------------------------------------
  GREEKS  -  Black-Scholes (closed form) vs Monte Carlo (bump)
----------------------------------------------------------------
  Greek        BS (call)     Monte Carlo
  Delta           0.4865          0.4855
  Gamma           0.0119          0.0118
  Vega            0.5618          0.5634
  Theta          -0.0890   (closed form)
  Rho             0.3111   (closed form)

----------------------------------------------------------------
  EXOTIC OPTIONS  (priced by Monte Carlo - no simple closed form)
----------------------------------------------------------------
  Vanilla European call        : $ 11.8363
  Asian (avg price) call       : $  5.6723   (+/- 0.0363)
  Up-and-out call @ $340.54   : $  5.7527   (knock-out prob 11.5%)
================================================================
```

### 4.2 The simulated process

**Figure 1** displays a sample of simulated price trajectories together with the
empirical 5th–95th percentile envelope. The defining qualitative feature is the
$\sqrt{t}$ widening of the envelope: the dispersion of the price grows with the
square root of the horizon, which is a direct consequence of the Brownian term in
the GBM dynamics. The median trajectory exhibits only a mild upward drift,
reflecting the modest risk-free growth accrued over a three-month horizon. The
option pays only along paths that terminate above the strike (the dashed line),
which on visual inspection constitute a substantial but minority share of the
envelope.

![Figure 1](images/price_paths.png)

***Figure 1.** Simulated price trajectories of AAPL under risk-neutral GBM over a
90-day horizon. Faint lines are individual paths; the shaded band is the 5th–95th
percentile envelope estimated from 20,000 paths.*

**Figure 2** shows the distribution of the terminal price $S_T$ obtained from
200,000 simulations. As anticipated in Section 2.3, the distribution is
right-skewed (lognormal) rather than symmetric. The expected terminal price,
$\mathbb{E}[S_T]$, lies marginally above the spot, consistent with the risk-free
drift. The shaded (in-the-money) region carries an estimated probability of
approximately 44% that the option finishes in the money (that is, $S_T > K$); the
option's value is, in essence, the probability-weighted average distance into this
region, discounted to the present.

![Figure 2](images/terminal_distribution.png)

***Figure 2.** Risk-neutral distribution of the simulated terminal price $S_T$.
The shaded region marks in-the-money outcomes; vertical lines indicate the strike,
the spot, and the expected terminal price.*

### 4.3 Validation against Black–Scholes

The credibility of the simulator rests on its agreement with the analytical
benchmark for the vanilla case. **Figure 3** traces the running estimate against
the number of simulated paths. Both the crude and the control-variate estimators
converge to the Black–Scholes price (the dashed reference), and the contracting
confidence bands provide a visual confirmation of the $N^{-1/2}$ rate. As reported
in Section 4.1, the Monte Carlo call and put prices lie within a few cents of
their closed-form values, and the analytical price falls inside the 95% confidence
interval in both cases.

![Figure 3](images/convergence.png)

***Figure 3.** Convergence of the Monte Carlo estimator to the Black–Scholes price
(log-scaled abscissa). The control-variate estimator (green) attains a markedly
narrower confidence band than the crude estimator (blue) at every sample size.*

### 4.4 Efficiency of variance reduction

**Figure 4** quantifies the benefit of variance reduction. The control variate
reduces the standard error from $0.063$ to $0.032$, approximately halving it.
Since variance scales as $N^{-1}$, halving the standard error is equivalent to a
fourfold increase in the number of paths; the right-hand panel reports this
efficiency gain as a factor of $3.8$. The antithetic estimator yields a negligible
improvement *for this contract* — an instructive and honest result. Antithetic
sampling is effective when the payoff is approximately antisymmetric in the
underlying Gaussian shock, a condition that the one-sided call payoff does not
satisfy. The choice of variance-reduction technique is therefore problem-specific.

![Figure 4](images/variance_reduction.png)

***Figure 4.** Standard error of the call-price estimator under each method (left)
and the corresponding variance-reduction factor relative to crude Monte Carlo
(right), at $N = 100{,}000$ paths.*

### 4.5 Sensitivities

The finite-difference Monte Carlo Greeks reproduce their closed-form counterparts
to two decimal places (Section 4.1), validating the bump-and-revalue scheme.
**Figure 5** plots the analytical Greeks as functions of the underlying price.
Delta follows the characteristic sigmoid from $0$ to $1$, equalling approximately
$0.5$ near the strike, where the contract resides. Gamma and Vega are bell-shaped
and peak near the strike, indicating that at-the-money options carry the greatest
convexity and the greatest sensitivity to volatility — the reason such options are
the instrument of choice for expressing volatility views.

![Figure 5](images/greeks_profile.png)

***Figure 5.** Black–Scholes Delta, Gamma, and Vega of the AAPL call as functions
of the underlying price. Dashed and dotted lines mark the strike and the current
spot.*

### 4.6 Path-dependent (exotic) options

**Figure 6** provides the economic context by relating the option's price to the
profit-and-loss realised at expiry. The profit profile is the terminal payoff
displaced downward by the premium computed above, so the long call becomes
profitable only beyond a break-even of approximately <span>$</span>302 (the strike plus the
premium): a correct directional view is insufficient unless the move exceeds the
cost of the option. The loss is bounded below by the premium, whereas the upside
is unbounded.

![Figure 6](images/payoff_diagram.png)

***Figure 6.** Terminal payoff (blue) and profit net of premium (green) for the
long call and long put. Shading distinguishes profit (green) from loss (red).*

Finally, the framework prices two path-dependent contracts that lack an elementary
closed form. The arithmetic-average **Asian** call is valued at <span>$</span>5.67,
substantially below the vanilla call: averaging the price over the option's life
attenuates the influence of extreme terminal values and thus lowers the value of
the convex payoff. The **up-and-out barrier** call, which is extinguished if the
price ever reaches <span>$</span>340.54 (an event with estimated probability of about 11.5%),
is likewise cheaper than the vanilla, since the holder forfeits precisely the most
favourable trajectories. Both results are economically coherent and illustrate the
principal advantage of the Monte Carlo approach.

---

## 5. Discussion

The empirical study supports three conclusions. First, the Monte Carlo estimator
is *correct*: it reproduces the Black–Scholes price for vanilla options to within
sampling error, and the analytical value lies within the reported confidence
interval. This validation is a prerequisite for trusting the same machinery on
exotic contracts, where no benchmark exists. Second, variance reduction delivers a
material and quantifiable improvement in statistical efficiency, but the
appropriate technique depends on the structure of the payoff. Third, the
finite-difference Greeks, computed with common random numbers, are accurate enough
to be useful for hedging.

The broader methodological point is that a Monte Carlo price is a *statistical
estimate* and should be reported as such. The practice adopted throughout — pairing
every price with a standard error and a confidence interval — converts an opaque
point estimate into an interpretable statement about precision, and makes the
trade-off between accuracy and computational cost explicit.

---

## 6. Limitations

The framework inherits the assumptions of the Black–Scholes–Merton model, and these
should be borne in mind when interpreting its output.

1. **Constant volatility.** GBM assumes a single, constant $\sigma$. Empirical
   option markets exhibit a volatility *smile/skew*, whereby implied volatility
   varies with strike and maturity. A stochastic-volatility model (e.g. Heston,
   1993) would relax this assumption.
2. **Historical versus implied volatility.** Volatility is estimated from realised
   returns, whereas traded prices embed forward-looking *implied* volatility. The
   prices reported here are therefore model-consistent fair values, not market
   quotes.
3. **European exercise.** The vanilla pricer assumes exercise only at maturity.
   American-style early exercise requires a regression-based scheme such as
   least-squares Monte Carlo (Longstaff and Schwartz, 2001).
4. **Idealised market.** Dividends, transaction costs, and stochastic interest
   rates are neglected, and a constant risk-free rate is assumed.
5. **Discrete barrier monitoring.** The barrier is monitored on a daily grid,
   which slightly underestimates the knock-out probability relative to continuous
   monitoring.

These are modelling choices rather than implementation defects; stating them
explicitly is itself a component of sound quantitative practice.

---

## 7. Conclusion and future work

This report has presented a Monte Carlo framework for option pricing that is
correct, statistically disciplined, and validated against an analytical benchmark.
The method's value lies in its generality: having been verified on the vanilla
case, it extends without modification to path-dependent payoffs for which no
closed form exists.

Several extensions would increase the framework's realism and efficiency:
calibration to implied volatility surfaces; a stochastic-volatility model such as
Heston to capture the smile; least-squares Monte Carlo for American exercise;
quasi-Monte Carlo (e.g. Sobol' sequences) to improve the convergence rate beyond
$N^{-1/2}$; and pathwise or likelihood-ratio estimators for the Greeks in place of
finite differences.

---

## 8. References

1. Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate
   Liabilities. *Journal of Political Economy*, 81(3), 637–654.
2. Merton, R. C. (1973). Theory of Rational Option Pricing. *Bell Journal of
   Economics and Management Science*, 4(1), 141–183.
3. Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
4. Hull, J. C. (2018). *Options, Futures, and Other Derivatives* (10th ed.).
   Pearson.
5. Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic
   Volatility. *The Review of Financial Studies*, 6(2), 327–343.
6. Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American Options by
   Simulation: A Simple Least-Squares Approach. *The Review of Financial Studies*,
   14(1), 113–147.
7. Boyle, P. P. (1977). Options: A Monte Carlo Approach. *Journal of Financial
   Economics*, 4(3), 323–338.

---

## Appendix A — Reproducibility

The environment is specified in `requirements.txt`; note that the standard normal
distribution is evaluated via Python's `statistics.NormalDist`, so SciPy is not a
dependency. All stochastic routines are seeded, and the figures and console output
above are regenerated by the commands below.

```bash
pip install -r requirements.txt

# Reproduce the console report of Section 4.1
python monte_carlo_engine.py AAPL --strike 290 --days 90 --type call

# Default to an at-the-money strike
python monte_carlo_engine.py TSLA --days 60

# Execute offline using the deterministic synthetic snapshot
python monte_carlo_engine.py --offline --strike 250 --days 90

# Regenerate Figures 1-6 into ./images
python generate_figures.py AAPL --strike 290 --days 90
```

*The figures and quoted parameters correspond to a single market snapshot and will
differ when the engine is re-run with current data. This report is intended for
educational purposes and does not constitute investment advice.*
