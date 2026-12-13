"""Small synthetic checks for the panel model."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluation import split
import panel


def sample(n=26):
    rng = np.random.default_rng(42)
    months = pd.period_range("2019-01", periods=n, freq="M").astype(str)
    seasonal = 2 + np.sin(np.arange(n) * np.pi / 6)
    sales = rng.uniform(0.7, 1.3, (20, n)) * seasonal * np.arange(1, 21)[:, None]
    table = pd.DataFrame(sales, columns=months)
    table.insert(0, "unit", "test")
    table.insert(0, "sku", np.arange(len(table)))
    return table


class PanelTests(unittest.TestCase):
    def test_calendar_repeats_a_stable_year(self):
        pattern = np.linspace(0.4, 1.6, 12)
        np.testing.assert_allclose(panel._calendar(np.tile(pattern, 2), smoothing=0), pattern[:3])
        np.testing.assert_allclose(panel._calendar(np.ones(18)), np.ones(3))

    def test_temporal_order_and_no_future_values(self):
        frame = sample()
        old, actual = split(frame, "2020-11")
        with patch("panel._index", wraps=panel._index) as calls:
            pred = panel.forecast(old)
        self.assertEqual(pred.shape, actual.shape)
        for call in calls.call_args_list:
            if len(call.args) == 1:
                continue
            past, labels = call.args
            n = past.shape[1]
            self.assertLessEqual(n + labels.shape[1], 23)
            np.testing.assert_array_equal(past, old.iloc[:, 2:n + 2].to_numpy())
            np.testing.assert_array_equal(labels, old.iloc[:, n + 2:n + 5].to_numpy())
        frame.iloc[:, -3:] *= -100
        newer, changed = split(frame, "2020-11")
        self.assertFalse(np.array_equal(changed, actual))
        np.testing.assert_allclose(pred, panel.forecast(newer))

    def test_no_sales_and_negative_returns(self):
        frame = sample()
        frame.iloc[:, 2:] = 0.0
        frame.iloc[0, 3] = -1.0
        self.assertTrue(np.all(panel.forecast(frame) == 0))

    def test_prediction_order_and_reproducibility(self):
        frame = sample()
        pred = panel.forecast(frame)
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_allclose(pred, panel.forecast(frame.iloc[::-1])[::-1], atol=1e-8)
        np.testing.assert_allclose(pred, panel.forecast(frame))

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            panel.forecast(sample(17))


if __name__ == "__main__":
    unittest.main()
