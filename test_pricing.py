"""Offline tests. Run with python -m unittest -v."""

import math
import unittest
from dataclasses import replace
from datetime import date
from unittest.mock import patch

import numpy as np

import pricing as p


class FormulaTests(unittest.TestCase):
    def test_reference_case(self):
        """Check the standard one-year example against fixed analytical prices."""
        c = p.Contract(100, 100, 365, 0.2, 0.05)
        np.testing.assert_allclose(
            p.black_scholes(c)["Price"], [10.4505835722, 5.5735260223], rtol=1e-9
        )

    def test_direct_integration(self):
        """Independently integrate each payoff against a normal density split at the strike."""
        c = p.Contract(97, 105, 273, 0.31, -0.01, 0.03)
        t = 273 / 365
        drift = (-0.01 - 0.03 - 0.31**2 / 2) * t
        width = 0.31 * math.sqrt(t)
        boundary = (math.log(105 / 97) - drift) / width
        x, w = np.polynomial.legendre.leggauss(64)
        for i, (a, b) in enumerate([(boundary, 12), (-12, boundary)]):
            z = (x + 1) * (b - a) / 2 + a
            payoff = np.abs(97 * np.exp(drift + width * z) - 105)
            density = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
            reference = math.exp(0.01 * t) * (b - a) / 2 * np.sum(w * density * payoff)
            self.assertAlmostEqual(p.black_scholes(c)["Price"][i], reference, places=10)

    def test_greeks(self):
        """Verify both legs and all unit scalings via centrally bumped formula prices."""
        c = p.Contract(120, 116, 137, 0.25, 0.039, 0.018)
        output = p.black_scholes(c)
        for greek, field, bump, scale in [
            ("Delta", "spot", 0.001, 1),
            ("Gamma", "spot", 0.01, 1),
            ("Theta/day", "days", 0.01, -1),
            ("Vega/pt", "vol", 1e-5, 0.01),
            ("Rho/pt", "rate", 1e-5, 0.01),
        ]:
            with self.subTest(greek=greek):
                prices = []
                for step in (-1, 0, 1):
                    changed = replace(c, **{field: getattr(c, field) + step * bump})
                    prices.append(np.array(p.black_scholes(changed)["Price"]))
                low, base, high = prices
                numeric = (high - low) * scale / (2 * bump)
                if greek == "Gamma":
                    numeric = (high - 2 * base + low) / bump**2
                np.testing.assert_allclose(output[greek], numeric, atol=1e-8, rtol=1e-6)

    def test_parity_and_bounds(self):
        """Check both discounted no-arbitrage bounds and dividend-adjusted put-call parity."""
        for strike in (55, 100, 160):
            for rate in (-0.02, 0.0, 0.05):
                c = p.Contract(100, strike, 365, 0.3, rate, 0.01)
                call, put = p.black_scholes(c)["Price"]
                gap = 100 * math.exp(-0.01) - strike * math.exp(-rate)
                self.assertAlmostEqual(call - put, gap)
                self.assertTrue(max(gap, 0) <= call <= c.prepaid)
                self.assertTrue(max(-gap, 0) <= put <= c.pv_strike)

    def test_implied_volatility(self):
        """Recover volatility from both premiums and reject impossible quotes."""
        c = replace(p.EXAMPLE, dividend=0.014)
        for side, premium in zip(("call", "put"), p.black_scholes(c)["Price"]):
            self.assertAlmostEqual(p.implied_volatility(replace(c, vol=0.3), premium, side), c.vol)
        for quote in (-1, 0, c.prepaid, math.nan):
            with self.assertRaises(ValueError):
                p.implied_volatility(c, quote, "call")

    def test_limits(self):
        """Use known discounted payoffs at expiration and with zero volatility."""
        expired = p.Contract(90, 100, 0, 0.25, 0.04)
        flat = p.Contract(110, 100, 365, 0, 0.04, 0.01)
        self.assertEqual(p.black_scholes(expired), {"Price": (0, 10)})
        self.assertEqual(p.simulate(expired).put.interval, (10, 10))
        self.assertAlmostEqual(
            p.simulate(flat).call.price, 110 * math.exp(-0.01) - 100 * math.exp(-0.04)
        )
        self.assertEqual(p.simulate(flat).units, 0)

    def test_invalid_inputs(self):
        """Reject invalid market values and malformed path budgets."""
        for changes in (
            {"spot": 0},
            {"strike": -1},
            {"vol": -0.1},
            {"days": -1},
            {"rate": math.inf},
        ):
            with self.assertRaises(ValueError):
                replace(p.EXAMPLE, **changes)
        for changes in ({"paths": 99}, {"paths": 1001}, {"seed": -1}, {"method": "typo"}):
            with self.assertRaises(ValueError):
                p.simulate(p.EXAMPLE, **changes)


class SimulationTests(unittest.TestCase):
    def test_fixed_seeds_and_budget(self):
        """Ensure the pilot consumes part of the budget and batch boundaries do not alter draws."""
        a = p.simulate(p.EXAMPLE, seed=8)
        self.assertEqual(a, p.simulate(p.EXAMPLE, seed=8))
        self.assertEqual(a.pilot_paths + 2 * a.units, 100_000)
        with patch.object(p, "BATCH", 777):
            b = p.simulate(p.EXAMPLE, seed=8)
        self.assertAlmostEqual(a.call.price, b.call.price)
        self.assertAlmostEqual(a.put.se, b.put.se)

    def test_antithetic_uncertainty(self):
        """Reconstruct the independent pair means and their standard error from raw shocks."""
        c = p.Contract(100, 100, 365, 0.2, 0.05)
        result = p.simulate(c, 10_000, 17, "paired")
        z = np.random.default_rng(17).standard_normal(5000)
        stock = 100 * np.exp(0.03 + 0.2 * np.stack([z, -z]))
        pairs = math.exp(-0.05) * np.maximum(stock - 100, 0).mean(axis=0)
        self.assertAlmostEqual(result.call.price, pairs.mean())
        self.assertAlmostEqual(result.call.se, pairs.std(ddof=1) / math.sqrt(5000))

    def test_control_variates(self):
        """Check a separate pilot, centered control, and independent holdout pairs by hand."""
        c = p.Contract(100, 110, 365, 0.32, 0.04, 0.01)
        run = p.simulate(c, 20_000, 7)
        z = np.random.default_rng(7).standard_normal(10_000)
        stock = 100 * np.exp(0.03 - 0.32**2 / 2 + 0.32 * np.stack([z, -z]))
        control = math.exp(-0.04) * stock.mean(axis=0) - 100 * math.exp(-0.01)
        pair = math.exp(-0.04) * np.maximum(stock - 110, 0).mean(axis=0)
        beta = np.cov(control[:1000], pair[:1000])[0, 1] / np.var(control[:1000], ddof=1)
        adjusted = pair[1000:] - beta * control[1000:]
        self.assertAlmostEqual(run.call.price, adjusted.mean())
        self.assertAlmostEqual(run.call.se, adjusted.std(ddof=1) / math.sqrt(9000))
        self.assertAlmostEqual(run.call.price - run.put.price, c.prepaid - c.pv_strike)

    def test_estimators_across_strikes(self):
        """Compare all three estimators with both analytical legs at fixed seeds."""
        for strike in (80, 100, 120):
            c = p.Contract(100, strike, 190, 0.35, 0.035, 0.012)
            for method in p.METHODS:
                run = p.simulate(c, 60_000, 52, method)
                for leg, expected in zip((run.call, run.put), p.black_scholes(c)["Price"]):
                    self.assertLess(abs(leg.price - expected), 5 * leg.se)

    def test_rare_tail(self):
        """An unobserved rare payoff should not produce a zero-width interval."""
        rare = p.Contract(100, 180, 30, 0.25, 0.03)
        self.assertGreater(p.black_scholes(rare)["Price"][0], 0)
        for method in p.METHODS:
            call = p.simulate(rare, 1000, method=method).call
            self.assertIsNone(call.interval)
            self.assertTrue(call.warning)


class MarketTests(unittest.TestCase):
    def test_rate_date_and_tenor(self):
        """Ignore future curves and stale observations, then interpolate before conversion."""
        xml = """<feed>
        <properties><NEW_DATE>2024-10-02</NEW_DATE><BC_1MONTH>8</BC_1MONTH><BC_3MONTH>9</BC_3MONTH></properties>
        <properties><NEW_DATE>2024-09-30</NEW_DATE><BC_1MONTH>4</BC_1MONTH><BC_3MONTH>5</BC_3MONTH></properties>
        </feed>"""
        rate, stamp = p.curve_rate(xml, date(2024, 10, 1), 365 / 6)
        self.assertEqual(stamp, date(2024, 9, 30))
        self.assertAlmostEqual(rate, 2 * math.log1p(0.045 / 2))
        self.assertIsNone(p.curve_rate(xml, date(2024, 12, 1), 30))

    def test_market_data(self):
        """Use the unadjusted spot and adjusted log returns and reject a missing quote."""
        import pandas as pd

        frame = pd.DataFrame(
            {"Close": [98, 102, 105], "Adj Close": [90, 94, 97]},
            index=pd.date_range(end=date.today(), periods=3),
        )
        with patch("yfinance.Ticker") as ticker:
            ticker.return_value.history.return_value = frame
            spot, vol, _ = p.market_snapshot("DEMO", 2)
            self.assertEqual(spot, 105)
            expected = np.std([math.log(94 / 90), math.log(97 / 94)], ddof=1) * math.sqrt(252)
            self.assertAlmostEqual(vol, expected)
            frame.iloc[-1, 1] = math.nan
            with self.assertRaises(ValueError):
                p.market_snapshot("DEMO", 2)


if __name__ == "__main__":
    unittest.main()
