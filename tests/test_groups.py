"""Свойства нормировки, мягкой группировки и оценки длительности отклонений."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import groups
import panel
import profiles
import relay
from forecast import GROUP_VARIANTS, predict


class GroupTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.sales = rng.lognormal(size=(83, 35)) * 3000.
        self.sales[:3] = 0.
        self.sales[3:7, :30] = 0.
        self.base = self.sales[:, -3:] * [.80, .64, .70]

    def test_partial_and_full_reconciliation(self):
        y, p = self.sales.copy(), self.base.copy()
        p[:, 2] = 0.
        proposed = 1.15 * p
        with patch("crest.proposed_levels", return_value=proposed):
            full = relay.reconcile(y, p)
            part = relay.reconcile(y, p, partial=True)
        year = y[:, -12:].sum(axis=1, keepdims=True)
        weight = (100 * year / year.sum()).clip(0, 1)
        initial = p + weight * (proposed - p)
        np.testing.assert_allclose(full.sum(0), p.sum(0))
        np.testing.assert_allclose(part.sum(0), np.sqrt(p.sum(0) * initial.sum(0)))
        self.assertTrue(np.isfinite(part).all() and (part >= 0).all())
        np.testing.assert_array_equal(part[:, 2], 0.)

    def test_adjustment_limits_by_sales_volume(self):
        out = relay.by_size(self.sales, self.base)
        self.assertTrue((abs(out - self.base) <= .060001 * self.base).all())
        np.testing.assert_array_equal(out[:3], 0.)

    def test_calendar_total_is_preserved_in_every_month(self):
        y, p = self.sales.copy(), self.base.copy()
        result = groups.adjust(y, p)
        np.testing.assert_allclose(result.sum(0), p.sum(0))
        self.assertFalse(np.allclose(result, p))
        self.assertTrue(np.isfinite(result).all() and (result >= 0).all())
        np.testing.assert_array_equal(y, self.sales)
        np.testing.assert_array_equal(p, self.base)

    def test_identical_anchors_and_sparse_history(self):
        y, p = self.sales[:15].copy(), self.base[:15].copy()
        y[-1] = y[-2]
        y[:, -1] = 0.
        p[:, 1] = 0.
        out = groups.adjust(y, p)
        np.testing.assert_allclose(out.sum(0), p.sum(0))
        np.testing.assert_allclose(groups.adjust(y[::-1], p[::-1]), out[::-1], atol=1e-8)
        np.testing.assert_array_equal(out[:, 1], 0.)

    def test_cadence_preserves_months_and_permutation(self):
        y = self.sales
        p = .32 * self.base
        p[:, 1] = 0.
        original = p.copy()
        changed = groups.cadence(y, p)
        self.assertTrue(np.isfinite(changed).all() and (changed >= 0).all())
        np.testing.assert_array_equal(p, original)
        np.testing.assert_allclose(changed.sum(axis=0), p.sum(axis=0))
        np.testing.assert_allclose(groups.cadence(y[::-1], p[::-1]), changed[::-1], atol=1e-8)
        self.assertGreater(abs(changed - p).max(), .01)
        np.testing.assert_array_equal(changed[:, 1], 0.)

    def test_cadence_ignores_empty_and_high_demand(self):
        y = self.sales
        p = y.mean(1, keepdims=True) * np.full(3, 1.5)
        for history, pred in ((y, p), (y[:1], p[:1]), (0 * y, p)):
            np.testing.assert_array_equal(groups.cadence(history, pred), pred)

    def test_no_group_change_at_high_demand(self):
        y = self.sales
        p = y.mean(1, keepdims=True) * np.full(3, 1.5)
        np.testing.assert_array_equal(groups.adjust(y, p), p)

    def test_degenerate_panels(self):
        for m in [1, 3]:
            y, p = self.sales[-m:], self.base[-m:]
            if m == 3:
                y = np.zeros_like(y)
            np.testing.assert_array_equal(groups.adjust(y, p), p)
        with self.assertRaises(ValueError):
            groups.adjust(self.sales[:, -17:], self.base)
        with self.assertRaises(ValueError):
            groups.adjust(self.sales, self.base[:, :2])

    def test_posterior_sums_to_one_even_for_extreme_log_scores(self):
        scores = np.array([[0., -10000., -10000.], [1., 1., 1.]])
        prob = profiles._posterior(scores, mixing=.08)
        self.assertTrue(np.isfinite(prob).all() and (prob >= 0).all())
        np.testing.assert_allclose(prob.sum(1), 1.)
        self.assertGreater(prob[0, 0], .99)
        np.testing.assert_allclose(prob, profiles._posterior(scores + 1e4, mixing=.08))

    def test_covariances_and_first_model(self):
        for n in [18, 23, 35]:
            index, future = panel._index(self.sales[:, :n], self.base)
            bank = profiles._movement_patterns(index, future)
            self.assertEqual(bank.shape, (5, 7, n + 3, n + 3))
            np.testing.assert_allclose(bank[0], profiles._annual_patterns(index, future))
            np.testing.assert_allclose(bank, bank.swapaxes(-1, -2))
            self.assertTrue(np.isfinite(np.linalg.cholesky(bank)).all())

    def test_persistence_correction_is_bounded(self):
        y, p = self.sales.copy(), self.base.copy()
        index, projected = panel._index(y, p)
        z = profiles.persistence(y, p, index, projected)
        self.assertTrue(np.isfinite(z).all() and (abs(z - p) <= .25001 * p).all())
        np.testing.assert_array_equal(y, self.sales)
        np.testing.assert_array_equal(p, self.base)

    def test_still_is_anchor_without_persistence(self):
        data = SimpleNamespace(sales=self.sales, dates=pd.period_range("2021-12", periods=3, freq="M"))
        expected = relay.refine(data, self.base, variant="still")
        with patch("profiles.persistence", side_effect=lambda y, p, g, f: p) as fit:
            actual = relay.refine(data, self.base, variant="anchor")
            fit.assert_called_once()
        np.testing.assert_array_equal(actual, expected)
        with patch("profiles.persistence", side_effect=AssertionError):
            relay.refine(data, self.base, variant="still")

    def test_noise_profiles_match_their_declared_bases(self):
        data = SimpleNamespace(sales=self.sales, dates=pd.period_range("2021-12", periods=3, freq="M"))
        for name, source, seasonal in [("cadence", "crest", True), ("leaf", "rise", True),
                                        ("board", "crest", False)]:
            with self.subTest(model=name):
                self.assertEqual(relay.initial_model(name), source)
                with patch("relay.by_size", wraps=relay.by_size) as size, \
                        patch("groups.cadence", wraps=groups.cadence) as noise, \
                        patch("groups.timing", side_effect=AssertionError):
                    result = relay.refine(data, self.base, variant=name)
                self.assertEqual(size.call_args.kwargs["seasonal"], seasonal)
                noise.assert_called_once()
                self.assertTrue(np.isfinite(result).all() and (result >= 0).all())
        with self.assertRaises(ValueError):
            relay.initial_model("unknown")

    def test_end_to_end_short_full_and_empty_histories(self):
        for n in [18, 35]:
            months = pd.period_range("2019-01", periods=n, freq="M").astype(str)
            frame = pd.DataFrame(self.sales[:, :n].copy(), columns=months)
            frame.insert(0, "unit", "test")
            frame.insert(0, "sku", [str(i) for i in frame.index])
            shuffled = frame.sample(frac=1, random_state=42)
            for name in GROUP_VARIANTS:
                pred = predict(frame, name)
                self.assertTrue(np.isfinite(pred).all() and (pred >= 0).all())
                np.testing.assert_allclose(predict(shuffled, name), pred[shuffled.index], atol=1e-8)
                zero = frame.copy()
                zero.iloc[:, 2:] = 0.
                np.testing.assert_array_equal(predict(zero, name), np.zeros_like(pred))


if __name__ == "__main__":
    unittest.main()
