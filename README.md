# Monte Carlo Options Pricing Engine

I wanted to see how close I could get to the Black-Scholes price of an option by simulating stock prices. My first version ran 100,000 paths and printed a price to four decimal places. When I changed the random seed, the last few digits moved. That left me with a better question. **How much accuracy am I actually getting from 100,000 simulations?**

I tested three ways to price the same European call and put. Across 100 seeds, the typical error on the call fell from **6.12 cents to 0.36 cents per share** with the same number of simulated prices.

## Start with one call and one put

I kept the AAPL inputs from my original example so I could compare versions without the stock price changing between runs. These are [fixed inputs](output/inputs.csv) for an exercise in pricing European options.

| Stock price | Strike | Days left | Annual volatility | Annual rate | Dividend yield |
|---:|---:|---:|---:|---:|---:|
| $246.63 | $220 | 90 | 16.13% | 4.34% | 0% |

Suppose the stock finishes at $240. The call lets me buy at $220, so its payoff is $20. The put expires worthless. If the stock finishes at $210, the put pays $10 and the call expires worthless. Those are exercise values before subtracting what I paid for the option.

![Simulated stock prices at expiration and the call and put payoffs on either side of the $220 strike.](output/payoffs.png)

The call paid something in 93.4% of the independent draws. That percentage comes from the model's risk-neutral distribution. I wouldn't use it to predict where AAPL will trade in 90 days.

## How I get a price

Both options can only be exercised at expiration. My original code saved 252 prices for every path and used the last one. Now I draw the final price directly from the same geometric Brownian motion model, in batches. This works because the payoff only depends on where the stock finishes.

```python
T = days / 365
Z = rng.standard_normal(paths)
final = spot * np.exp((rate - dividend - 0.5 * vol**2) * T + vol * np.sqrt(T) * Z)
call = np.exp(-rate * T) * np.maximum(final - strike, 0).mean()
put = np.exp(-rate * T) * np.maximum(strike - final, 0).mean()
```

This is the basic version. I use the interest rate less the dividend yield as the risk-neutral drift, average each payoff and discount it back to today. Black-Scholes gives me a formula price under the same assumptions, so I can measure the simulation error directly.

### One run with seed 42

| Per share | Monte Carlo | Black-Scholes | Standard error | Approx. 95% sampling interval |
|:--|--:|--:|--:|--:|
| Call | $29.44591 | $29.44495 | $0.00360 | $29.43885 to $29.45297 |
| Put | $0.47416 | $0.47321 | $0.00360 | $0.46710 to $0.48122 |

The default method was within a tenth of a cent on both options in this run. The two errors match because I estimate the cheaper option and use put-call parity to get the other one. The interval only measures randomness in the calculation with the inputs fixed.

## Does it hold up across seeds?

I repeated each run with seeds 0 through 99 and compared the results with Black-Scholes. I used root mean squared error (RMSE) so that positive and negative misses wouldn't cancel out.

![Call price RMSE over six simulation budgets. At 100,000 draws, plain sampling had 6.12 cents of error, paired draws 1.36 and the control method 0.36.](output/convergence.png)

| Method at 100,000 prices | Call RMSE | Put RMSE |
|:--|--:|--:|
| Independent draws | 6.12¢ | 0.80¢ |
| Antithetic pairs | 1.36¢ | 0.84¢ |
| Pairs with a control variate and parity | **0.36¢** | **0.36¢** |

**Pairing** means I use each normal draw twice, once as `Z` and once as `-Z`. I average those two payoffs and count the pair as one independent observation. That helped the call a lot. The put actually did slightly worse with pairing alone in this experiment.

**The control variate** uses something I already know. The expected discounted stock price is `spot × exp(-dividend × T)`. When a simulation misses that target, I use the difference to adjust the payoff estimate. A separate pilot run sets the size of the correction. At the default budget, 8,192 simulated prices go to the pilot and the remaining 91,808 form 45,904 independent pairs.

**Put-call parity** gives me the call price minus the put price, `spot × exp(-dividend × T) - strike × exp(-rate × T)`. For this example, I estimate the put and add that difference to get the call. Since this method enforces parity, I also test the two independently calculated formula prices and check each payoff by numerical integration.

[Prices by method](output/prices.csv) · [Errors and interval coverage across seeds](output/convergence.csv)

## What I learned by changing the inputs

Moving volatility from 16.13% to 17.13% raised the formula price of the call by about **15 cents**. That single input change mattered much more than the remaining simulation error. It also made me curious about what happens when the stock is closer to the strike.

![Call prices by stock price and volatility. The circled base case is $29.44 at a $246.63 stock price and 16.13% volatility.](output/scenarios.png)

At a stock price of $220, moving from 12% to 35% volatility raises the call from $6.46 to $16.35. At $275, the same change takes it from $57.34 to $59.09. The option near the strike is much more sensitive to volatility in this example.

### Reading the Greeks

The engine calculates these sensitivities from the Black-Scholes formula. Each one describes a small change while holding the other inputs fixed.

| Greek | Call | Put | What changes |
|:--|--:|--:|:--|
| Delta | 0.9452 | −0.0548 | Option value per $1 rise in the stock |
| Gamma | 0.0056 | 0.0056 | Delta per $1 rise in the stock |
| Theta | −0.0364 | −0.0105 | Option value per calendar day that passes |
| Vega | 0.1358 | 0.1358 | Option value per percentage point of volatility |
| Rho | 0.5022 | −0.0345 | Option value per percentage point of interest rate |

![Call delta steepens and gamma peaks near the strike as expiration approaches.](output/greeks.png)

With seven days left, a small move around $220 can change delta quickly. That's the spike in gamma on the right. With 90 days left, the same change in delta happens across a wider range of stock prices.

[Scenario grid for both options](output/scenarios.csv) · [Full precision Greeks](output/greeks.csv)

## Run it

From the project folder, create an environment and run the saved example. I tested it with Python 3.9.6 on macOS. The example, reports and tests all work offline after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pricing.py --example
```

To try a different contract or work backward from a hypothetical call premium of $2.50, use decimal annual rates and volatility.

```bash
python pricing.py --spot 100 --strike 105 --days 60 --vol 0.25 --rate 0.04 --dividend 0.01 --premium 2.50 --side call
```

That premium implies about **26.54% volatility**. The solver checks the European price bounds and uses bisection. It reports implied volatility separately so you can compare it with the 25% input.

```bash
# Compare methods and change the simulation budget
python pricing.py --example --method plain --paths 100000 --seed 42
python pricing.py --example --method paired
python pricing.py --example --method control

# Use a ticker with recent data, or follow the original interactive prompts
python pricing.py --ticker AAPL --strike 250 --days 90 --lookback 20
python "Monte Carlo Options.py"

# Rebuild the four figures and five tables, then run the offline tests
python report.py
python -m unittest -v
```

### Where the inputs come from

Ticker mode takes the latest available daily close from [Yahoo Finance through yfinance](https://github.com/ranaroussi/yfinance). I estimate historical volatility from the sample standard deviation of 20 adjusted daily log returns times the square root of 252. You can change the window or supply `--vol` directly.

For the rate, I interpolate between maturities on the [US Treasury par yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve) dated on or before the stock observation. I use the one-month point for shorter contracts and convert the quote to a continuous rate using a semiannual convention. This is a flat-rate approximation. Use `--rate` for a specific discount rate and `--dividend` for a continuous yield. The default dividend assumption is zero.

### What I checked and where it stops

The [tests](test_pricing.py) cover numerical integration, all five Greeks using small input changes, parity, implied volatility, expiry, zero volatility, market inputs and the simulation's standard errors. When fewer than 30 independent observations have positive payoffs on the simulated leg, the engine flags the sample and withholds the interval.

The [engine](pricing.py) assumes constant volatility, rates and dividend yield. It does not model early exercise, individual dividend payments, jumps or a volatility surface. I use AAPL as the underlying for a hypothetical European contract. The script doesn't fetch a listed option premium, so matching Black-Scholes tells me how accurately I solved this model, not how closely it matches a trading price.

I used [Ohio State's Black-Scholes notes](https://math.osu.edu/~ban.1/5632/black_scholes.pdf) for the pricing formulas and [Boyle, Broadie and Glasserman](https://business.columbia.edu/faculty/research/monte-carlo-methods-security-pricing-0) for the Monte Carlo methods.

For the four figures, I followed the exhibit layouts in [Morgan Stanley's February 28, 2025 presentation to the Walgreens Boots Alliance board](https://www.sec.gov/Archives/edgar/data/1618921/000119312525135574/d946494dex99c13.htm). I used pages 14 and 26 for the sensitivity table, page 29 for the stacked charts and page 32 for the line charts. The numbers come from this project.
