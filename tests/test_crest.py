"""Поправки к форме зимнего спроса и согласование крупных рядов."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import crest
import guard
import panel
from forecast import predict


class CrestTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.sales = rng.lognormal(size=(144, 35)) * 2200
        self.sales[:6, -7:] = 0.
        self.base = self.sales[:, -3:] * np.array([.95, .80, 1.05])

    def test_timing_without_continuous_sales(self):
        sparse = self.sales.copy()
        sparse[:, -7] = 0.
        result = crest.timing_rate(sparse, panel._index(sparse))
        np.testing.assert_array_equal(result, np.zeros((len(sparse), 1)))

    def test_balanced_demand_has_no_shift(self):
        flat = np.ones((100, 24))
        np.testing.assert_allclose(crest.timing_rate(flat, panel._index(flat)), 0.)
        flat[:, -3:] *= 1.4
        self.assertTrue((crest.timing_rate(flat, panel._index(flat)) > 0).all())

    def test_own_series_excluded(self):
        weights = []
        original = crest._mean

        def check(values, scores):
            weights.append(np.isneginf(scores).sum(1))
            return original(values, scores)

        with patch("crest._mean", side_effect=check):
            crest.related_products(self.sales, self.base)
        self.assertTrue(weights)
        np.testing.assert_array_equal(np.concatenate(weights), 1)

    def test_at_boundary_all_tied_neighbors_share_the_last_slot(self):
        # 47 явных соседей, три претендента на последнее место и сам товар.
        paths = np.zeros((51, 3))
        paths[47:50] = [[3., 12., 0.], [6., 0., 0.], [9., 0., 3.]]
        paths[-1] = 10000.
        scores = np.array([[.2] * 47 + [0.] * 3 + [-np.inf]])
        expected = paths[47:50].mean(axis=0) / (47 * np.exp(1.) + 1)
        result = crest._mean(paths, scores)
        np.testing.assert_allclose(result[0], expected)
        order = np.random.default_rng(42).permutation(len(paths))
        np.testing.assert_allclose(crest._mean(paths[order], scores[:, order]), result)

    def test_monthly_totals_and_input_immutability(self):
        y, p = self.sales.copy(), self.base.copy()
        out = crest.related_products(y, p)
        self.assertTrue(np.isfinite(out).all() and (out >= 0).all())
        np.testing.assert_allclose(out.sum(0), p.sum(0))
        self.assertFalse(np.allclose(out, p))
        np.testing.assert_array_equal(y, self.sales)
        np.testing.assert_array_equal(p, self.base)

    def test_one_product_and_zero_total(self):
        np.testing.assert_array_equal(crest.related_products(self.sales[:1], self.base[:1]), self.base[:1])
        self.base[:, 0] = 0.
        out = crest.related_products(self.sales, self.base)
        np.testing.assert_array_equal(out[:, 0], 0.)
        self.assertTrue(np.isfinite(out).all())

    def test_recovery_only_uses_complete_pairs(self):
        for months in ([11, 12, 1], [2, 3, 4], [6, 7, 8]):
            np.testing.assert_array_equal(crest.recovery(self.sales, self.base, months), self.base)
        for months, n, j in [([1, 2, 3], 24, 0), ([12, 1, 2], 23, 1)]:
            sales = np.tile([1., 3.] + [1.] * 10, (4, 2))[:, :n]
            base = np.ones((4, 3)) * 10
            out = crest.recovery(sales, base, months)
            np.testing.assert_allclose(out[:, j], 8.8)
            np.testing.assert_allclose(out[:, j+1], 11.2)
            np.testing.assert_allclose(out.sum(1), base.sum(1))
            np.testing.assert_array_equal(base, 10.)

    def test_balance_and_independence_of_row_order(self):
        months = pd.period_range("2019-01", periods=35, freq="M").astype(str)
        frame = pd.DataFrame(self.sales, columns=months)
        frame.insert(0, "unit", "test")
        frame.insert(0, "sku", [str(i) for i in frame.index])
        out = predict(frame, "crest")
        self.assertAlmostEqual(out.sum(), guard.forecast(frame).sum(), places=6)
        shuffled = frame.sample(frac=1, random_state=42)
        again = predict(shuffled, "crest")
        np.testing.assert_allclose(again, out[shuffled.index], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
