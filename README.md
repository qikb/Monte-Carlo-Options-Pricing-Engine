# Monte Carlo Options Pricing Engine

**Python | NumPy | Matplotlib | yfinance**

This is a class-project-style Monte Carlo option pricer for European call and put options. I built it like a finance student trying to connect the theory from derivatives class to a working Python model: simulate the stock many times, calculate the option payoff in each future state, discount the expected payoff back to today, then compare the result against Black-Scholes.

---

## What the Project Does

The engine estimates the fair value of a European call and put option on a stock. It can either:

1. pull a live stock price, recent realized volatility, and the 10-year Treasury yield with `yfinance`, or
2. use fixed inputs so the same assumptions always produce the same report and graphs.

For each run, it outputs:

- Monte Carlo call and put prices
- standard errors and 95% confidence intervals for the simulated prices
- Black-Scholes call and put prices as a closed-form benchmark
- terminal stock price distribution statistics
- probability that the call or put finishes in the money
- Black-Scholes Greeks: Delta, Gamma, Theta, Vega, and Rho
- four graphs that make the simulation easier to interpret

The model is for **European-style options**, meaning exercise only happens at expiration.

---

## Financial Idea Behind the Model

The simulation assumes the stock follows **Geometric Brownian Motion (GBM)**:

```text
dS / S = r dt + sigma dW
```

In plain English:

- `S` is the stock price.
- `r` is the risk-free rate used for risk-neutral pricing.
- `sigma` is annualized volatility.
- `dW` is the random shock that makes each simulated future path different.

For every simulated path, the model looks at the ending stock price:

- Call payoff: `max(S_T - K, 0)`
- Put payoff: `max(K - S_T, 0)`

Then it discounts the average payoff back to today:

```text
Option Price = exp(-rT) * average simulated payoff
```

That is the key Monte Carlo pricing idea: an option is worth the present value of its expected payoff under risk-neutral assumptions.

---

## Files Produced by the Sample Run

The included sample run writes its results into `outputs/`:

- `outputs/monte_carlo_report.txt`
- `outputs/simulated_price_paths.png`
- `outputs/terminal_price_distribution.png`
- `outputs/price_convergence.png`
- `outputs/option_payoff_diagram.png`

---

## How to Run It

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the reproducible class-project example used in this README:

```bash
python3 "Monte Carlo Options.py" \
  --ticker AAPL \
  --spot 200 \
  --strike 205 \
  --days 90 \
  --rate 0.0425 \
  --volatility 0.24 \
  --simulations 100000 \
  --seed 42 \
  --output-dir outputs
```

Run it with live market data:

```bash
python3 "Monte Carlo Options.py" --ticker AAPL --strike 205 --days 90
```

In live mode, the script pulls the latest available close from Yahoo Finance, estimates annualized volatility from the latest 20 trading days of returns, and uses the 10-year Treasury yield ticker `^TNX` as the risk-free rate.

---

## Sample Inputs

For the project output below, I used controlled assumptions instead of live data so the graphs and numbers are reproducible:

| Input | Value |
| --- | ---: |
| Ticker | AAPL |
| Spot price | $200.00 |
| Strike price | $205.00 |
| Days to expiration | 90 |
| Risk-free rate | 4.25% |
| Annualized volatility | 24.00% |
| Simulations | 100,000 |
| Time steps | 62 |
| Random seed | 42 |

The option is slightly out of the money for the call because the strike is above the current stock price.

---

## Sample Output

```text
========================================================================
MONTE CARLO OPTIONS PRICING ENGINE - AAPL
========================================================================
Data source:                 manual inputs supplied by the user
Stock Price (S):             $200.00
Strike Price (K):            $205.00
Time to Expiry:              90 calendar days (0.2466 years)
Risk-Free Rate (r):          4.25%
Volatility (sigma):          24.00%
Simulations:                 100,000
Time Steps per Path:         62
Random Seed:                 42
------------------------------------------------------------------------
OPTION VALUE ESTIMATES
------------------------------------------------------------------------
Monte Carlo Call Price:      $8.2646
Monte Carlo Put Price:       $11.0025
Call Std. Error:             $0.0442
Put Std. Error:              $0.0440
Call 95% Confidence Int.:    [$8.1779, $8.3513]
Put 95% Confidence Int.:     [$10.9162, $11.0888]
Black-Scholes Call Price:    $8.2076
Black-Scholes Put Price:     $11.0706
------------------------------------------------------------------------
SIMULATED TERMINAL PRICE DISTRIBUTION
------------------------------------------------------------------------
Mean Terminal Price:         $202.2333
Median Terminal Price:       $200.8169
5th / 50th / 95th Percentile:$165.1134 / $200.8169 / $244.3875
Prob. Call Finishes ITM:     43.13%
Prob. Put Finishes ITM:      56.87%
------------------------------------------------------------------------
BLACK-SCHOLES GREEKS
------------------------------------------------------------------------
Greek                 Call           Put
Delta               0.4762       -0.5238
Gamma               0.0167        0.0167
Theta/day          -0.0629       -0.0392
Vega/1% vol         0.3955        0.3955
Rho/1% rate         0.2146       -0.2856
------------------------------------------------------------------------
PLAIN-ENGLISH INTERPRETATION
------------------------------------------------------------------------
A call delta of 0.48 means the call is expected to move about $0.48 for a $1 move in the stock, holding the other inputs constant.
A put delta of -0.52 means the put tends to gain value when the stock falls.
The call theta of $-0.0629 per day estimates daily time decay from being one day closer to expiration.
Vega of $0.3955 means a one-percentage-point increase in implied volatility would add roughly that amount to either option's value.
========================================================================
```

### What I Take Away From the Output

The Monte Carlo call price is **$8.2646**, while the Black-Scholes call price is **$8.2076**. Those are close, which is a good sign because both methods are pricing the same European option under similar assumptions. The small difference is normal because Monte Carlo uses random sampling.

The call has a **43.13%** chance of finishing in the money in the simulation. That makes sense because the strike is $205 and the stock starts at $200, so the call begins slightly out of the money. The put has the opposite probability because it benefits when the final price is below the strike.

The confidence interval is also important. The call estimate is not just "$8.2646 exactly"; with this simulation, the 95% confidence interval is approximately **$8.1779 to $8.3513**. If I increased the number of simulations, that interval should get tighter.

---

## Graphs and What They Mean

### 1. Simulated Stock Price Paths

![Simulated stock price paths](outputs/simulated_price_paths.png)

This graph shows a sample of the possible future stock price paths produced by the GBM simulation. Each blue line is one potential path for the stock over the 90-day option life. The red dashed line is the $205 strike.

As a finance student, I read this as the "range of stories" the model thinks could happen. Some paths finish above the strike, where the call option has value. Other paths finish below the strike, where the put option has value. The wider the volatility input, the more spread out these paths would become.

### 2. Terminal Price Distribution

![Terminal stock price distribution](outputs/terminal_price_distribution.png)

This histogram shows where the stock price ended across all 100,000 simulations. The red dashed line marks the strike, and the dark vertical line marks the mean terminal stock price.

This matters because the option payoff depends only on the final price for a European option. The area to the right of the strike represents simulations where the call finishes in the money. The area to the left represents simulations where the put finishes in the money.

### 3. Monte Carlo Price Convergence

![Monte Carlo price convergence](outputs/price_convergence.png)

This graph shows how the Monte Carlo price estimate changes as more simulated paths are added. The solid lines are the running Monte Carlo call and put estimates. The dashed lines are the Black-Scholes prices.

The main lesson is that Monte Carlo starts noisy with a small number of simulations, then stabilizes as the number of paths grows. This is why using 100,000 simulations is better than using only a few hundred. More paths reduce sampling error, although they also require more computation.

### 4. Option Payoff Diagram

![Option payoff diagram](outputs/option_payoff_diagram.png)

This graph shows the expiration payoff formulas directly. The call payoff is zero until the stock price rises above the strike, then it increases dollar-for-dollar. The put payoff is highest when the stock finishes far below the strike and falls to zero when the stock ends above the strike.

This chart is useful because it separates payoff from price. The payoff is what happens at expiration. The price today is the discounted expected value of all those possible payoffs.

---

## Greeks Interpretation

The Greeks translate the option price into risk exposures:

- **Delta**: directional exposure to the stock. The call delta is 0.4762, so the call behaves like roughly 0.48 shares of stock for a small price move.
- **Gamma**: how quickly delta changes. A positive gamma means the option's directional exposure changes as the stock moves.
- **Theta**: time decay. The call theta is -0.0629 per day, meaning the call loses about 6.3 cents per day from time passing, all else equal.
- **Vega**: volatility exposure. Vega is 0.3955, so a 1 percentage point increase in volatility adds about 39.6 cents to the option value.
- **Rho**: interest-rate exposure. The call rho is positive because higher rates reduce the present value of paying the strike later, while put rho is negative.

---

## Model Limitations

This project is educational and should not be treated as trading advice. The main simplifications are:

- GBM assumes constant volatility and normally distributed log returns.
- It does not model volatility smiles, jumps, earnings events, liquidity, bid-ask spreads, or early exercise.
- Historical realized volatility from Yahoo Finance is not the same thing as market-implied volatility.
- The Black-Scholes Greeks are analytical Greeks under the same simplifying assumptions, not a full risk system.

Even with those limitations, the project is useful because it shows the core logic behind risk-neutral pricing and why Monte Carlo methods are powerful for derivatives.
