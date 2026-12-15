"""Квартальная поправка, привязка групп ко времени и календарная модель."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import exposure
import groups
import panel
from forecast import predict


class SeasonTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.sales = rng.lognormal(size=(90, 35)) * 300
        self.base = self.sales[:, -3:] * [.80, .60, .85]

    def test_partial_membership(self):
        y = self.sales
        volume = y[:, -12:].mean(1)
        for k, (leaders, membership) in zip((12, 24, 48), groups._groups(y, panel._index(y), volume)):
            self.assertEqual(membership.shape, (len(y), k))
            np.testing.assert_array_equal(leaders, np.argsort(-volume)[:k])
            np.testing.assert_allclose(membership.sum(axis=1), 1.)
            self.assertTrue((membership >= 0).all())

    def test_group_before_quarter(self):
        observations = []
        method = groups._groups

        def observe(y, *args):
            observations.append(y.copy())
            return method(y, *args)

        with patch("groups._groups", side_effect=observe):
            groups.quarter_signal(self.sales)
        self.assertEqual(len(observations), 1)
        np.testing.assert_array_equal(observations[0], self.sales[:, :-3])

    def test_own_change_is_excluded_from_the_group_mean(self):
        # Одинаковые ряды удерживают индекс рынка постоянным.
        flat = np.ones((60, 35))
        flat[0, -3:] = 2.
        gain = groups.quarter_signal(flat)
        self.assertAlmostEqual(gain[0], 0.)
        self.assertTrue((gain[1:] < 0.).all())
        flat[0, -3:] = .5
        loss = groups.quarter_signal(flat)
        self.assertAlmostEqual(loss[0], 0.)
        self.assertTrue((loss[1:] > 0.).all())

    def test_quarter_is_volume_neutral(self):
        p = self.base.copy()
        p[:, 2] = 0.
        result = groups.quarter(self.sales, p)
        np.testing.assert_allclose(result.sum(0), p.sum(0))
        self.assertTrue(np.isfinite(result).all() and (result >= 0).all())
        np.testing.assert_array_equal(result[:, 2], 0.)
        single = groups.quarter_signal(self.sales[:1])
        np.testing.assert_array_equal(single, 0.)

    def test_timing_ties_do_not_depend_on_row_order(self):
        y = self.sales.copy()
        y[:52] = 1000.
        original = groups.timing(y, self.base)
        other = groups.timing(y[::-1], self.base[::-1])
        np.testing.assert_allclose(original, other[::-1], atol=1e-8)
        self.assertTrue((original >= 0).all())

    def test_calendar_boundaries(self):
        full = exposure.exposure(35, "2019-01")
        later = exposure.exposure(19, "2020-05")
        np.testing.assert_allclose(full[-len(later):], later)
        # 29 дней, 20 будней, 19 рабочих дней в феврале високосного 2020 года.
        self.assertAlmostEqual(full[13], (29 / 30.4 + 20 / 21.75 + 19 / 20.6) / 3)
        self.assertAlmostEqual(full[-2], (31 / 30.4 + 21 / 21.75 + 16 / 20.6) / 3)
        np.testing.assert_array_equal(exposure.multiplier(self.sales, self.base * 0, "2019-01"), 1.)

    def test_half_and_full_calendar_adjustments(self):
        months = pd.period_range("2019-01", periods=35, freq="M").astype(str)
        frame = pd.DataFrame(self.sales, columns=months)
        frame.insert(0, "unit", "test")
        frame.insert(0, "sku", [str(i) for i in frame.index])
        beam = predict(frame, "beam")
        bridge = predict(frame, "bridge")
        orbit = predict(frame, "orbit")
        np.testing.assert_allclose(bridge**2, beam * orbit, atol=1e-8)
        np.testing.assert_allclose(orbit, beam * exposure.multiplier(self.sales, beam, "2019-01"))


if __name__ == "__main__":
    unittest.main()
