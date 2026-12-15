"""Инварианты переноса спроса между тремя месяцами."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import early
import guard
import panel
import rise
from forecast import predict


class TimingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.sales = rng.exponential(size=(80, 35)) * 150
        self.sales[:3] = 0
        self.sales[3:7, :29] = 0
        self.index = panel._index(self.sales)
        months = pd.period_range("2019-01", periods=35, freq="M").astype(str)
        self.history = pd.DataFrame(self.sales, columns=months)
        self.history.insert(0, "unit", "test")
        self.history.insert(0, "sku", [str(i) for i in range(len(self.history))])

    def test_equal_split_and_capacity_limit(self):
        original = np.array([[80., 12., 1.], [80., 8., 4.], [0., 0., 0.]])
        for rate in [-5., -.1, 0., .05, 2.]:
            forecast = rise.redistribute(original, rate)
            self.assertTrue((forecast >= 0).all())
            np.testing.assert_allclose(forecast.sum(1), original.sum(1))
        np.testing.assert_allclose(rise.redistribute(original, .1)[0], [72, 16, 5])
        np.testing.assert_allclose(rise.redistribute(original, -1)[0], [82, 11, 0])

    def test_timing_and_spike_are_bounded(self):
        correction = rise.timing(self.sales)
        self.assertEqual(correction.shape, (80, 3))
        self.assertTrue((np.abs(correction) <= .12).all())
        spike = rise.spike(self.sales, self.index)
        self.assertEqual(spike.shape, (80, 1))
        self.assertTrue(((0 <= spike) & (spike <= .6)).all())

    def test_shift_is_relative_to_the_market(self):
        flat = np.ones((20, 24)) * 100
        flat[0, -1] = 250
        pulse = rise.spike(flat, np.ones(24))
        self.assertGreater(pulse[0, 0], 0)
        np.testing.assert_allclose(pulse[1:], 0.)

    def test_winter_total_and_permutation(self):
        result = predict(self.history, "rise")
        self.assertTrue(np.isfinite(result).all() and (result >= 0).all())
        self.assertAlmostEqual(result.sum(), guard.forecast(self.history).sum(), places=7)
        perm = self.history.sample(frac=1, random_state=42)
        np.testing.assert_allclose(predict(perm, "rise"), result[perm.index], atol=1e-8)

    def test_zero_market(self):
        self.history.iloc[:, 2:] = 0.
        for variant in ["guard", "early", "rise", "crest"]:
            np.testing.assert_array_equal(predict(self.history, variant), np.zeros((80, 3)))

    def test_mixed_season_preserves_warm_columns(self):
        frame = self.history.iloc[:, :-1]
        early_pred = early.forecast(frame)
        rise_pred = predict(frame, "rise")
        np.testing.assert_allclose(early_pred[:, 0], rise_pred[:, 0])
        self.assertFalse(np.allclose(early_pred[:, 1:], rise_pred[:, 1:]))
        with patch("rise.adjust", side_effect=AssertionError("unexpected winter correction")):
            warm = self.history.iloc[:, :-3]
            np.testing.assert_allclose(predict(warm, "rise"), predict(warm, "early"))


if __name__ == "__main__":
    unittest.main()
