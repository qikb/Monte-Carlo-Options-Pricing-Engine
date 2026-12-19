# Monte Carlo Options Pricing Engine

I started with a simple question. If I simulate 100,000 possible stock prices, how much can I trust the option price I get back?

I used an example where I could check my answer against the Black-Scholes formula. With the same number of simulated prices, I brought the typical error on the call down from **6.12 cents to 0.36 cents per share**.

## What the buyer gets

I used a hypothetical Apple option with a **$220 strike** and **90 days left**. The strike is the price the buyer can trade at. A call gives the right to buy, and a put gives the right to sell. These are European options, so the buyer can only exercise that right at expiration.

If Apple ends at $240, the call pays $20 and the put pays nothing. If it ends at $210, the put pays $10 and the call pays nothing. To work out a buyer's profit, I'd still have to account for what they paid for the option.

![The stock finished above the strike in 93.4% of simulations. The lower chart shows the payoff on each side of $220.](output/option-payoffs.png)

I kept the [starting numbers](output/inputs.csv) fixed so I could compare methods fairly. Apple starts at $246.63, annual volatility is 16.13%, the interest rate is 4.34% and the dividend yield is zero. The 93.4% figure comes from a model built for pricing. I wouldn't use it to predict where Apple will trade.

## How I priced it

My first version calculated a whole path for each stock price. For these options, only the last price matters. Now I draw those final prices directly, calculate the payoff for each one and average them. Then I discount the average because the payment comes in 90 days.

With the random seed set to 42, the default method gave me these [results](output/prices.csv):

| Per share | Simulation | Black-Scholes | Approximate 95% interval |
|:--|--:|--:|--:|
| Call | $29.44591 | $29.44495 | $29.43885 to $29.45297 |
| Put | $0.47416 | $0.47321 | $0.46710 to $0.48122 |

The interval measures how much the simulation can vary when the inputs stay the same. It doesn't account for picking the wrong volatility.

## Was that just a lucky run?

I reran each method with 100 different random seeds. I measured the gap from the formula using root mean squared error, which gives extra weight to bigger misses.

![The call price error decreases as the simulation count rises. Paired draws with an adjustment have the lowest error at all six budgets.](output/pricing-error.png)

| Method at 100,000 prices | Call error | Put error |
|:--|--:|--:|
| Independent draws | 6.12¢ | 0.80¢ |
| Paired draws | 1.36¢ | 0.84¢ |
| Pairs with an adjustment and put-call parity | **0.36¢** | **0.36¢** |

**Pairing** means using each random shock twice, once with its original sign and once with the opposite sign. That helped the call, but the put actually got a little worse.

**The adjustment** uses something I know in advance. In this example with no dividends, the average final stock price discounted back to today should equal the starting price. When the simulation misses that target, I use the difference to adjust the option estimate. This is called a control variate. I use 8,192 of the 100,000 simulated prices to estimate how large an adjustment to make.

**Put-call parity** gives me the difference between the call and put prices under these assumptions. I estimate the cheaper option, here the put, and use that difference to get the call. That's why the last row has the same error on both sides.

[All six simulation sizes and interval results](output/convergence.csv)

## What mattered more than simulation error?

Increasing volatility from 16.13% to 17.13% raised the formula price by about **15 cents**. That one change mattered much more than the remaining error in the simulation.

![The base case is $29.44. Each row changes annual volatility and each column changes the starting stock price.](output/call-values.png)

I also tried changing the time left on the option. With only a week left, a small move near $220 can change how much the call reacts to the next dollar of movement.

![Call delta and gamma at 7, 30 and 90 days. Gamma peaks near the strike as expiration approaches.](output/call-sensitivity.png)

These measures are often called the Greeks. Each one changes one input at a time.

| Measure | Call | Put | Approximate change measured |
|:--|--:|--:|:--|
| Delta | 0.9452 | −0.0548 | Option price for a $1 rise in the stock |
| Gamma | 0.0056 | 0.0056 | Delta for a $1 rise in the stock |
| Theta | −0.0364 | −0.0105 | Option price as one day passes |
| Vega | 0.1358 | 0.1358 | Option price for a one-point increase in volatility |
| Rho | 0.5022 | −0.0345 | Option price for a one-point increase in rates |

[Both options across scenarios](output/scenarios.csv) · [Full precision Greeks](output/greeks.csv)

## Run it

From the project folder on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pricing.py --example
python report.py
python -m unittest -v
```

The example and [tests](test_pricing.py) run offline after installation. The report writes its own plots and tables to [output](output/). The charts here are separate snapshots. Add `--method plain`, `--method paired` or `--method control` to the example command to compare methods.

To work backward from a hypothetical $2.50 call price, try this. The volatility that makes the formula match that price is about 26.54%.

```bash
python pricing.py --spot 100 --strike 105 --days 60 --vol 0.25 --rate 0.04 --dividend 0.01 --premium 2.50 --side call
```

For a recent stock price instead of the fixed example:

```bash
python pricing.py --ticker AAPL --strike 250 --days 90 --lookback 20
```

Ticker mode uses [Yahoo Finance through yfinance](https://github.com/ranaroussi/yfinance) for the latest close and recent price changes. It estimates a rate from the [US Treasury yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve). You can override the inputs with `--vol`, `--rate` and `--dividend`. Use decimals for annual rates.

The [engine](pricing.py) assumes constant rates, dividend yield and volatility. It doesn't allow early exercise or fetch a traded option price. Matching the formula checks my calculations, not the market value of a listed contract.

I used [Ohio State's Black-Scholes notes](https://math.osu.edu/~ban.1/5632/black_scholes.pdf) for the formulas and [Boyle, Broadie and Glasserman](https://business.columbia.edu/faculty/research/monte-carlo-methods-security-pricing-0) for the simulation methods.
