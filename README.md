# Monte Carlo Options Pricing Engine

**A quant-style options pricer built on risk-neutral Monte Carlo simulation.**
`Python` · `NumPy` · `Matplotlib` · `yfinance`

> *Course-style project write-up.* This started as a one-file script that prices a
> European call/put by simulating stock prices and averaging the payoff. I rebuilt
> it into something closer to what a desk quant would actually trust: every price
> now comes with an **error bar**, the simulation uses **variance-reduction tricks**
> to get more accuracy for the same compute, the results are **validated against the
> closed-form Black-Scholes price**, and the engine can handle **exotic options**
> (Asian and barrier) that have no clean formula. Below I explain what the engine
> does, the finance behind it, and — most importantly — **how to read each chart**.

---

## Table of contents
1. [What the engine does](#1-what-the-engine-does)
2. [The finance: why simulate at all?](#2-the-finance-why-simulate-at-all)
3. [What I improved over the baseline script](#3-what-i-improved-over-the-baseline-script)
4. [Project structure](#4-project-structure)
5. [How to run it](#5-how-to-run-it)
6. [Sample output (live AAPL snapshot)](#6-sample-output-live-aapl-snapshot)
7. [The charts — what they show and what they mean](#7-the-charts--what-they-show-and-what-they-mean)
8. [Validation and results](#8-validation-and-results)
9. [Assumptions and limitations](#9-assumptions-and-limitations)
10. [Where I'd take it next](#10-where-id-take-it-next)
11. [References](#11-references)

---

## 1. What the engine does

You give it a ticker, a strike price, and a number of days to expiry. It then:

1. **Pulls live market data** from Yahoo Finance — the current stock price, an
   estimate of annualised volatility from the last year of returns, and the
   10-year Treasury yield as the risk-free rate.
2. **Simulates tens of thousands of possible future price paths** for the stock
   under the *risk-neutral* version of Geometric Brownian Motion.
3. **Prices the option** as the average payoff across all those simulated futures,
   discounted back to today — and reports a **95% confidence interval** so you know
   how trustworthy the number is.
4. **Computes the Greeks** (Delta, Gamma, Vega, Theta, Rho) both from the
   closed-form Black-Scholes formula and, independently, from the simulation.
5. **Prices exotic options** (Asian and barrier) that don't have a tidy formula.
6. **Draws six explanatory charts** so the output can actually be interpreted, not
   just printed.

---

## 2. The finance: why simulate at all?

The core idea of modern option pricing is the **risk-neutral valuation** theorem.
It says the fair value of an option today is the **expected payoff at expiry,
discounted at the risk-free rate** — but where the expectation is taken in a
"risk-neutral world" in which every asset drifts at the risk-free rate `r`:

$$
\text{Price} = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\!\left[\,\text{payoff}(S_T)\,\right]
$$

To compute that expectation we model the stock with **Geometric Brownian Motion
(GBM)**. Under the risk-neutral measure the price follows the stochastic
differential equation

$$
dS_t = r\,S_t\,dt + \sigma\,S_t\,dW_t,
$$

which has the exact solution

$$
S_T = S_0 \cdot \exp\!\Big[\big(r - \tfrac{1}{2}\sigma^2\big)T + \sigma\sqrt{T}\,Z\Big],
\qquad Z \sim \mathcal{N}(0,1).
$$

For a plain European call or put we could just plug into **Black-Scholes** and be
done. So why simulate? Two reasons, and they're the whole point of this project:

- **Generality.** The moment the payoff depends on the *path* (an average price, a
  barrier being touched, an early-exercise rule) the closed form breaks down.
  Monte Carlo doesn't care — if you can simulate the path, you can price the
  payoff. That's why real trading desks lean on it for exotics.
- **Intuition.** Simulation makes the *distribution of outcomes* visible. You can
  literally see the probability the option finishes in the money, how uncertain the
  estimate is, and how the answer converges as you add more paths.

The trade-off is that Monte Carlo is **noisy** — the answer wiggles around the true
value with an error that only shrinks like \(1/\sqrt{N}\). A big part of being a good
quant is taming that noise, which is what the variance-reduction section is about.

---

## 3. What I improved over the baseline script

The original script did the essential thing — simulate GBM and average the call/put
payoff — but it reported a single number with no sense of accuracy, and it only
handled vanilla options. Here's what I added, and *why each one matters*:

| Upgrade | What it is | Why a quant cares |
|---|---|---|
| **Standard errors + 95% CIs** | Every MC price now reports its sampling error. | A price with no error bar is not a price. The CI tells you how many paths you actually need. |
| **Antithetic variates** | For each random draw `Z`, also use `-Z`. | Induces negative correlation between paired payoffs, lowering variance at zero extra cost. |
| **Control variate** | Subtract a correlated quantity with a *known* mean — here the discounted terminal price, whose expectation is exactly `S₀`. | Cut the standard error by ~2× on this example, equivalent to a **~3.8× simulation speed-up for free**. |
| **Black-Scholes benchmark** | Closed-form price + Greeks. | Lets me *prove* the simulator is correct on vanilla options before trusting it on exotics. |
| **Exotic payoffs** | Arithmetic-average **Asian** and **barrier** (knock-out/knock-in) options. | These are exactly the products that *require* simulation — no clean formula exists. |
| **Monte Carlo Greeks** | Delta/Gamma/Vega by bump-and-revalue with **common random numbers**. | Shows how risk sensitivities are computed when no formula is available; CRN keeps the differences from being swamped by noise. |
| **Cleaner volatility estimate** | Annualised standard deviation of *daily log returns* over a full year. | More stable than reading a single 20-day rolling number off the end of the series. |
| **Robust, reproducible design** | Modular classes, seeded RNG, and an offline synthetic-data fallback. | Reproducible results and code that still runs when the network (or Yahoo) is down. |

---

## 4. Project structure

```
.
├── monte_carlo_engine.py   # the engine: GBM simulation, pricing, Greeks, exotics, CLI
├── generate_figures.py     # produces the six charts in ./images
├── requirements.txt        # dependencies (no scipy needed)
├── images/                 # generated charts used in this README
└── README.md               # this write-up
```

The engine is organised around a few small, readable pieces:

- `MarketData` / `OptionContract` — plain containers for the inputs.
- `BlackScholes` — the closed-form analytical benchmark and Greeks.
- `MonteCarloEngine` — path simulation, European/Asian/barrier pricing, variance
  reduction, finite-difference Greeks, and convergence diagnostics.
- `fetch_market_data` — live data pull with a synthetic fallback.

---

## 5. How to run it

```bash
pip install -r requirements.txt

# Price a 90-day $290 call on Apple using live data
python monte_carlo_engine.py AAPL --strike 290 --days 90 --type call

# Defaults to an at-the-money strike if you don't supply one
python monte_carlo_engine.py TSLA --days 60

# No internet? Use the deterministic synthetic snapshot
python monte_carlo_engine.py --offline --strike 250 --days 90

# Regenerate every chart in ./images
python generate_figures.py AAPL --strike 290 --days 90
```

---

## 6. Sample output (live AAPL snapshot)

The run below was taken on a **live AAPL snapshot in late June 2026**
(spot **$283.78**, volatility **23.68%**, risk-free rate **4.37%**), pricing a
**90-day $290 call** — i.e. a slightly out-of-the-money bet that Apple rises.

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

**How to read this output:**

- **MC vs BS.** The Monte Carlo call price ($11.92) lands right next to the
  Black-Scholes value ($11.88), and Black-Scholes sits inside the 95% confidence
  interval. That's the sanity check that the simulator is wired up correctly.
- **Variance reduction.** All three methods agree on the price (~$11.9), but the
  control variate's standard error (0.032) is half the standard one (0.063). Since
  Monte Carlo error scales like \(1/\sqrt{N}\), halving the error is like running
  **~4× more paths** — for essentially no extra work.
- **Greeks.** The bumped Monte Carlo Greeks match the closed-form ones to a few
  decimal places, confirming the sensitivities are trustworthy.
- **Exotics.** The Asian call ($5.67) is much cheaper than the vanilla ($11.84)
  because averaging the price smooths out the big upside spikes. The up-and-out
  barrier call is also cheaper than vanilla because you forfeit the payoff entirely
  if Apple ever trades above $340.54 (an 11.5% chance here).

---

## 7. The charts — what they show and what they mean

I generated six charts. Each one is meant to make a different part of the model
*visible*. (All are produced by `generate_figures.py` from the same AAPL snapshot.)

### 7.1 Simulated price paths — "the cone of possibilities"

![Simulated price paths](images/price_paths.png)

**What it shows.** 250 individual simulated futures for AAPL (the faint blue
spaghetti), the shaded **5th–95th percentile band** computed from 20,000 paths, the
**median path** (dark line), the option **strike** (orange dashed), and today's
**spot** (red dot).

**How to read it.** Each thin line is one possible journey the stock could take over
the next 90 days under the model. Notice the band **fans out** the further into the
future you look — uncertainty grows with the square root of time, which is why the
cone widens rather than staying parallel. The median barely drifts up: over three
months the risk-free drift is small, so the *typical* outcome is "roughly where we
started." The option only pays off for paths that finish **above the orange strike
line**, and you can see that's a meaningful but minority slice of the cone — which
foreshadows the next chart.

### 7.2 Distribution of prices at expiry — "where do we land?"

![Terminal price distribution](images/terminal_distribution.png)

**What it shows.** A histogram of the 200,000 simulated **terminal prices** \(S_T\).
The **green bars are in-the-money** (the call pays off), blue bars expire worthless.
Vertical lines mark the strike, today's spot, and the expected terminal price
\(\mathbb{E}[S_T]\).

**How to read it.** This is the engine's actual view of the future, and it's **not a
bell curve — it's skewed right (lognormal)**. That asymmetry is a direct consequence
of GBM: a stock can't fall below zero, but it can in principle rise without limit, so
the right tail is longer. The expected terminal price sits slightly *above* today's
spot because of the risk-free drift. The label reports **P(finishes in-the-money) ≈
44%** — the share of the green area. The option's value is essentially the average
*distance into the green region*, discounted to today. Seeing the distribution makes
it obvious why the call isn't worth much: a large chunk of probability mass lands to
the left of the strike and pays nothing.

### 7.3 Convergence — "how many simulations is enough?"

![Monte Carlo convergence](images/convergence.png)

**What it shows.** The running price estimate as the number of simulated paths grows
(log scale on the x-axis), with shaded **95% error bands**, for two methods: plain
**standard MC** (blue) and the **control-variate MC** (green). The black dashed line
is the exact Black-Scholes price.

**How to read it.** With only a hundred paths the estimate is all over the place and
the error band is enormous. As paths accumulate, both estimates **funnel toward the
true Black-Scholes value** and the bands tighten — visual proof of the \(1/\sqrt{N}\)
convergence rate. The key takeaway is that the **green band is dramatically narrower
than the blue band at every sample size**: the control variate reaches a given
accuracy with far fewer paths. This is the picture I'd show to justify using variance
reduction instead of just brute-forcing more simulations.

### 7.4 Payoff and profit diagrams — "what do I actually make?"

![Payoff and profit diagrams](images/payoff_diagram.png)

**What it shows.** For both a long call and a long put: the **payoff at expiry**
(blue, the classic hockey-stick) and the **profit** (green, payoff minus the premium
you paid). The strike and the **breakeven** price are marked, and the profit region
is shaded green where you make money and red where you lose.

**How to read it.** The payoff line is what the option is *worth* at expiry; the
profit line is that minus the premium the engine just computed, so it's shifted down
by the cost of the option. For the call you only start making money once AAPL clears
the **breakeven of ~$302** (strike $290 + ~$11.92 premium) — being right about
direction isn't enough, you have to be right by *more than the premium*. The most you
can lose is the premium (the flat red floor), while the upside is unbounded. The put
mirrors this on the downside. These diagrams tie the abstract "price" back to the
P&L a trader would actually experience.

### 7.5 Variance reduction — "more accuracy for free"

![Variance reduction comparison](images/variance_reduction.png)

**What it shows.** *Left:* the standard error of the call price under each method at
100,000 paths. *Right:* the same information expressed as an **equivalent
simulation speed-up** relative to standard Monte Carlo.

**How to read it.** Lower bars on the left are better — a smaller standard error
means a more precise price. The **control variate roughly halves the error** versus
standard MC. Because variance falls like \(1/N\), halving the standard error is worth
about **4× the paths**, which is what the right panel shows (~3.8×). Antithetic
variates barely help *here* — and that's an honest, instructive result: antithetic
sampling works best when the payoff is roughly anti-symmetric in the random shock,
whereas a one-sided call payoff doesn't benefit much. Knowing *which* trick to reach
for is part of the craft.

### 7.6 The Greeks across spot prices — "how the risk changes"

![Greeks profiles](images/greeks_profile.png)

**What it shows.** Black-Scholes **Delta, Gamma, and Vega** for the call as a
function of the underlying spot price, holding everything else fixed. The dashed line
is the strike; the dotted red line is today's spot.

**How to read it.**
- **Delta** (sensitivity to a $1 move in the stock) is an **S-curve** from 0 to 1.
  Deep out-of-the-money the call barely reacts to the stock; deep in-the-money it
  moves almost dollar-for-dollar. Near the strike — where we are now — Delta is about
  0.5, i.e. the call gains roughly 50¢ per $1 move in AAPL.
- **Gamma** (how fast Delta itself changes) is a **bell curve peaking at the strike**.
  This is where the option's risk is most "unstable" and where hedging needs the most
  rebalancing.
- **Vega** (sensitivity to volatility) is also bell-shaped and peaks near the strike:
  at-the-money options are the most sensitive to changes in implied volatility, which
  is exactly why traders express volatility views with near-the-money options.

Together these explain *why* the option is priced the way it is and how its risk
profile would shift if the stock moved.

---

## 8. Validation and results

The whole engine hangs on one principle: **don't trust a simulator you haven't
checked against a known answer.** For vanilla European options Black-Scholes gives
that answer, and the engine reproduces it:

- The Monte Carlo call and put prices both fall within their 95% confidence intervals
  of the closed-form values (differences of only a few cents on ~$12–15 options).
- The bumped Monte Carlo Greeks (Delta, Gamma, Vega) match the analytical Greeks to
  ~2 decimal places.

Having passed those checks on the vanilla case, I trust the same machinery on the
exotics — where there's no formula to fall back on. The results there are also
economically sensible: the **Asian** option is cheaper than the vanilla (averaging
dampens volatility) and the **knock-out barrier** is cheaper still (you surrender the
payoff if the barrier is breached).

---

## 9. Assumptions and limitations

Being explicit about a model's assumptions is half of using it responsibly:

- **Constant volatility.** GBM assumes a single, constant `σ`. Real markets show
  *volatility smiles/skews* — implied vol varies with strike and maturity. A natural
  next step is a stochastic-volatility model (e.g. Heston).
- **Historical, not implied, volatility.** I estimate `σ` from past returns. Option
  prices in the market embed *implied* volatility, which is forward-looking and
  usually differs. So these are "model-fair" values, not quotes you'd see on a
  screen.
- **European exercise.** The vanilla pricer assumes exercise only at expiry.
  American-style early exercise needs a different method (e.g. Longstaff–Schwartz
  least-squares Monte Carlo).
- **No dividends or transaction costs**, and a constant risk-free rate.
- **Discrete barrier monitoring.** The barrier is checked at daily steps, which
  slightly underestimates knock-out probability versus continuous monitoring.

None of these are flaws in the *implementation* — they're modelling choices, and
naming them is exactly what a careful analyst should do.

---

## 10. Where I'd take it next

- **Implied volatility & calibration:** invert market option prices to back out
  implied vol and price off that instead of historical vol.
- **Heston / stochastic volatility** to capture the vol smile.
- **Least-squares Monte Carlo (Longstaff–Schwartz)** for American options.
- **Quasi-Monte Carlo** (Sobol sequences) for even faster convergence.
- **Greeks via pathwise / likelihood-ratio methods** instead of finite differences.

---

## 11. References

- Hull, J. C. *Options, Futures, and Other Derivatives.*
- Glasserman, P. *Monte Carlo Methods in Financial Engineering.*
- Black, F. & Scholes, M. (1973), "The Pricing of Options and Corporate Liabilities."

---

*Built as a learning project. Market data via Yahoo Finance through `yfinance`; the
figures above reflect a single AAPL snapshot and will differ when you re-run with
fresh data. **Nothing here is investment advice.***
