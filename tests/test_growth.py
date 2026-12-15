"""Проверки смены роста, профилей и границ зимнего сезона."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import early
import guard
import panel
import profiles


def sample(last="2021-11", n=27):
    dates = pd.period_range(end=last, periods=n, freq="M")
    rng = np.random.default_rng(42)
    values = rng.uniform(10, 100, size=(35, n))
    values[0] = 0
    values[1, :-5] = 0
    frame = pd.DataFrame(values, columns=dates.astype(str))
    frame.insert(0, "unit", "test")
    frame.insert(0, "sku", [str(i) for i in range(len(values))])
    return frame


class GrowthTests(unittest.TestCase):
    def test_constant_and_accelerating_market(self):
        self.assertEqual(guard.growth(np.ones(18)), 0.)
        index = np.exp(.008 * np.arange(30))
        index[-5:] *= 1.3
        rates = np.log(index[12:] / index[:-12])
        expected = .35 * np.median(rates) + .1 * np.median(rates[-6:])
        self.assertAlmostEqual(guard.growth(index), expected)

    def test_slowdown_reduces_the_trend(self):
        index = np.exp(.01 * np.arange(35))
        index[-6:] *= .85
        rates = np.log(index[12:] / index[:-12])
        normal = .35 * np.median(rates) + .1 * np.median(rates[-6:])
        self.assertLess(guard.growth(index), normal)
        self.assertGreater(guard.growth(index), rates[-6:].mean())
        self.assertAlmostEqual(guard.growth(index), guard.growth(index * 10))

    def test_stable_and_inactive_items(self):
        history = sample(n=18)
        sales = panel.sales_matrix(history)
        sales[1] = 13
        index = panel._index(sales)
        pred = profiles.forecast(sales, index, panel._calendar(index))
        np.testing.assert_array_equal(pred[:2], [[0.] * 3, [13.] * 3])
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred >= 0).all())


class SeasonTests(unittest.TestCase):
    def test_profile_weights_and_history_normalization(self):
        index = np.exp(.012 * np.arange(28))
        curves, prior = early._curves(index, np.array([.8, .7, .9]))
        self.assertEqual(curves.shape, (22, 31))
        np.testing.assert_allclose(curves[:, :28].mean(axis=1), 1)
        self.assertAlmostEqual(prior.sum(), 1)
        self.assertTrue((curves > 0).all() and (prior > 0).all())

    def test_winter_shifts_are_bounded(self):
        for factor in [.1, 1., 8.]:
            index = np.ones(30)
            index[-3:] *= factor
            base = panel.seasonal_curve(index, np.clip(guard.growth(index), -.15, .18), .5)
            shift = early.winter_index(index) / base - 1
            self.assertTrue(np.max(abs(shift)) <= .15 + 1e-12)
            self.assertLessEqual(shift[0] * shift[1], 0.)
            self.assertLessEqual(shift[0] * shift[2], 0.)
            if factor == 1.:
                np.testing.assert_allclose(shift, 0., atol=1e-12)

    def test_only_cold_months_use_winter_response(self):
        for last, cold in [("2021-10", [False, True, True]), ("2021-01", [True, False, False]),
                           ("2021-08", [False] * 3), ("2021-11", [True] * 3)]:
            history = sample(last)
            ordinary = early.forecast(history)
            with patch("early.asymmetric", return_value=np.zeros_like(ordinary)):
                altered = early.forecast(history)
            np.testing.assert_array_equal(np.any(abs(ordinary - altered) > 1e-10, axis=0), cold)

    def test_forecast_does_not_depend_on_file_order(self):
        history = sample()
        shuffled = history.sample(frac=1., random_state=42)
        for method in (early.forecast, guard.forecast):
            pred = method(history)
            np.testing.assert_allclose(pred[shuffled.index], method(shuffled), atol=1e-9)
            self.assertTrue(np.isfinite(pred).all() and (pred >= 0).all())


if __name__ == "__main__":
    unittest.main()
