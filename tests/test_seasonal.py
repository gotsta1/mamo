"""Проверки сезонной чувствительности и устойчивости на вырожденных рядах."""

import unittest
import numpy as np

from seasonal import _personal, _sensitivity, _season_weights


class SeasonalTests(unittest.TestCase):
    def test_stronger_seasonality_has_larger_slope(self):
        index = np.tile([0.6, 0.8, 1.0, 1.2, 1.6, 1.9, 1.7, 1.5, 1.4, 1.1, 0.9, 0.7], 2)
        sales = np.stack([np.ones_like(index), index, index**2])
        slope = _sensitivity(sales, index)
        self.assertTrue(np.all(np.diff(slope) > 0))
        np.testing.assert_allclose(_sensitivity(sales * 10, index), slope)
        self.assertTrue(0.9 < slope[1] < 1.1)

    def test_season_boundaries(self):
        low, personal, nearby = _season_weights([3, 4, 10, 11, 12, 1, 2])
        np.testing.assert_array_equal(low, [True, False, False, True, True, True, True])
        self.assertTrue(np.all(1 - personal - nearby > 0))
        self.assertTrue(np.all(personal[low] > personal[~low].max()))

    def test_constant_and_zero(self):
        sales = np.array([[0.] * 18, [12.] * 18])
        pred = _personal(sales, np.ones(18))
        np.testing.assert_allclose(pred, [[0.] * 3, [12.] * 3])

    def test_demand_scale(self):
        rng = np.random.default_rng(42)
        sales = rng.uniform(1, 8, size=(5, 35))
        index = rng.uniform(0.8, 1.3, size=35)
        np.testing.assert_allclose(_personal(5 * sales, index), 5 * _personal(sales, index))


if __name__ == "__main__":
    unittest.main()
