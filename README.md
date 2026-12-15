# Monte Carlo Options Pricing Engine

This Python script estimates the value of European calls and puts. Enter a ticker, a strike price and the number of calendar days to expiration. The script simulates 100,000 stock price paths, discounts the average option payoff and reports four Black–Scholes sensitivities.

The output is a model estimate. The script uses historical stock prices and a Treasury yield as inputs. It does not download market quotes for options.

## Run the model

From the repository folder, run these commands in a Python environment with internet access.

```bash
python -m pip install numpy yfinance
python "Monte Carlo Options.py"
```

Use a ticker with sufficient price history, a positive strike and a positive number of days. Results depend on the latest data available from Yahoo Finance.

## How the estimate works

1. Use the last available closing price from the stock’s one-year history.
2. Estimate annual volatility by multiplying the standard deviation of the latest 20 daily percentage returns by the square root of 252.
3. Use the latest available 10-year Treasury yield from `^TNX` as a constant risk-free rate. Convert calendar days to years by dividing by 365.
4. Simulate geometric Brownian motion over 252 equal steps to expiration on each of 100,000 paths. The script fixes the NumPy random seed at 42.
5. At expiration, calculate the call payoff as `max(final price − strike, 0)` and the put payoff as `max(strike − final price, 0)`. Discount each average payoff to the present.

## Worked example

The saved AAPL example uses a stock price of $246.63, a strike of $220, 90 days to expiration, a 4.34% annual rate and 16.13% annual volatility. These inputs are a historical snapshot. Running the script later can change the inputs even with the same seed.

| Estimated value per share | Call | Put |
| --- | ---: | ---: |
| Monte Carlo | $29.4275 | $0.4777 |
| Black–Scholes reference, calculated separately | $29.4450 | $0.4732 |

The small difference reflects sampling error in the simulation. The script prints the Monte Carlo estimates and uses the Black–Scholes formulas for the sensitivities below.

| Sensitivity | Call | Put | Interpretation |
| --- | ---: | ---: | --- |
| Delta | 0.9452 | −0.0548 | Approximate change in option value for a $1 rise in the stock |
| Gamma | 0.0056 | 0.0056 | Approximate change in delta for a $1 rise in the stock |
| Theta | −0.0364 | −0.0105 | Approximate change in option value over one calendar day |
| Vega | 0.1358 | 0.1358 | Approximate change in option value for a one-percentage-point rise in annual volatility |

Each sensitivity holds the other inputs fixed.

## Assumptions and limitations

The model assumes exercise at expiration, no dividends, constant volatility and a constant interest rate. The 10-year yield can differ from the rate for the option’s maturity. Historical volatility can differ from the implied volatility embedded in an option quote. These choices affect the estimate even when the simulation is precise.
