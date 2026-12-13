"""Проверки календарных аналогов на искусственных рядах."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import neighbors


def table(values):
    months = pd.period_range("2019-01", periods=values.shape[1], freq="M").astype(str)
    frame = pd.DataFrame(values, columns=months)
    frame.insert(0, "unit", "test")
    frame.insert(0, "sku", np.arange(len(values)).astype(str))
    return frame


class NeighborTests(unittest.TestCase):
    def test_calendar_and_exclusion_of_same_item(self):
        values = np.full((2, 23), 2.0)
        values[0] = 5
        values[1, 11:14] = [2, 4, 6]
        prediction = neighbors.forecast(table(values))
        np.testing.assert_allclose(prediction[0], [5, 10, 15])

    def test_history_of_donors_stops_before_labels(self):
        frame = table(np.ones((4, 35)))
        with patch("neighbors._profile", wraps=neighbors._profile) as calls:
            neighbors.forecast(frame)
        self.assertEqual([(c.args[0].shape[1], c.args[1]) for c in calls.call_args_list],
                         [(35, 18), (23, 18), (35, 11), (11, 11)])

    def test_fallback_and_zeros(self):
        values = np.ones((3, 23))
        values[:, :11] = 0
        values[1, -3:] = [0, 3, 6]
        values[2] = 0
        np.testing.assert_allclose(neighbors.forecast(table(values)), [[1]*3, [3]*3, [0]*3])

    def test_weighted_median_by_month(self):
        ratios = np.array([[[1, 7, 3], [3, 4, 1], [2, 3, 5]]])
        weights = np.array([[1, 4, 2]])
        np.testing.assert_array_equal(neighbors._weighted_median(ratios, weights), [[3, 4, 1]])

    def test_row_permutation(self):
        rng = np.random.default_rng(42)
        frame = table(rng.lognormal(size=(41, 35)))
        order = rng.permutation(len(frame))
        np.testing.assert_array_equal(neighbors.forecast(frame)[order], neighbors.forecast(frame.iloc[order]))


if __name__ == "__main__":
    unittest.main()
