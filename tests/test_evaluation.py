import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import baselines, load_train, make_submission, metrics, split


def example_train():
    months = pd.period_range("2019-01", periods=22, freq="M").astype(str)
    values = np.vstack([np.arange(22), -np.arange(22)])
    train = pd.DataFrame(values, columns=months, index=[10, 4])
    train.insert(0, "unit", ["kg", "pc"])
    train.insert(0, "sku", [19, 3])
    return train


class EvaluationTests(unittest.TestCase):
    def test_split_and_baselines_use_only_history_in_file_order(self):
        train = example_train()
        cutoff = "2020-03"
        history, actual = split(train, cutoff)
        pd.testing.assert_frame_equal(history, train.loc[:, :cutoff])
        np.testing.assert_array_equal(actual, [[15, 16, 17], [-15, -16, -17]])
        self.assertEqual(list(history.columns[-4:]), ["2019-12", "2020-01", "2020-02", cutoff])
        self.assertEqual(list(history["sku"]), [19, 3])

        expected = {
            "seasonal": [[3, 4, 5], [-3, -4, -5]],
            "last": [[14, 14, 14], [-14, -14, -14]],
            "mean12": [[8.5, 8.5, 8.5], [-8.5, -8.5, -8.5]],
        }
        predictions = baselines(history)
        self.assertEqual(set(predictions), set(expected))
        for name, prediction in predictions.items():
            np.testing.assert_array_equal(prediction, expected[name])

        changed = train.copy()
        changed.loc[:, "2020-04":] += 1000
        changed_history, changed_actual = split(changed, cutoff)
        pd.testing.assert_frame_equal(changed_history, history)
        np.testing.assert_array_equal(changed_actual, actual + 1000)
        for name, prediction in baselines(changed_history).items():
            np.testing.assert_array_equal(prediction, predictions[name])
        self.assertNotEqual(
            metrics(history, actual, predictions["last"])["wape"],
            metrics(changed_history, changed_actual, predictions["last"])["wape"],
        )

    def test_split_rejects_missing_cutoff_insufficient_months_and_calendar_gap(self):
        train = example_train()
        for cutoff in ("2021-01", "2019-12", "2020-08"):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                split(train, cutoff)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            split(train.drop(columns="2019-08"), "2020-03")
        columns = list(train.columns)
        columns[2], columns[3] = columns[3], columns[2]
        with self.assertRaisesRegex(ValueError, "chronological order"):
            split(train.loc[:, columns], "2020-03")

    def test_load_train_checks_keys_and_numbers(self):
        train = example_train()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            train.to_csv(path, index=False)
            loaded = load_train(path)
            self.assertEqual(loaded["sku"].tolist(), ["19", "3"])
            np.testing.assert_array_equal(loaded.iloc[:, 2:], train.iloc[:, 2:])

            invalid = train.assign(sku=[19, 19])
            invalid.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "SKUs must be unique"):
                load_train(path)

            invalid = train.assign(**{"2020-01": [np.inf, 0]})
            invalid.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "finite numbers"):
                load_train(path)

    def test_metrics_keep_zero_scale_in_wape_and_use_absolute_actuals(self):
        months = pd.period_range("2019-01", periods=13, freq="M").astype(str)
        history = pd.DataFrame(0.0, index=range(3), columns=months)
        history.insert(0, "sku", [19, 3, 7])
        history.insert(1, "unit", ["kg", "pc", "pc"])
        history["2020-01"] = [-2, 4, 0]
        actual = np.array([[-3, 0, 3], [4, 2, -6], [0, -5, 0]])
        prediction = np.array([[-1, 2, 5], [2, 0, -8], [1, 1, 1]])
        result = metrics(history, actual, prediction)
        self.assertEqual(result["wape"], 20 / 23)
        self.assertEqual(result["median_mase"], 0.75)
        self.assertEqual(result["share_lt1"], 0.5)
        self.assertEqual(result["n_mase"], 2)

        only_constant = metrics(history.iloc[2:], actual[2:], prediction[2:])
        self.assertEqual(only_constant["wape"], 8 / 5)
        self.assertEqual(only_constant["n_mase"], 0)
        self.assertTrue(np.isnan(only_constant["median_mase"]))
        self.assertTrue(np.isnan(only_constant["share_lt1"]))

    def test_metrics_reject_bad_arrays_and_undefined_wape(self):
        history, actual = split(example_train(), "2020-03")
        with self.assertRaisesRegex(ValueError, "shape"):
            metrics(history, actual, actual.T)
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            metrics(history, actual, np.full_like(actual, np.nan))
        with self.assertRaisesRegex(ValueError, "WAPE is undefined"):
            metrics(history, np.zeros_like(actual), actual)

    def test_submission_uses_test_id_order_and_checks_keys(self):
        history, _ = split(example_train(), "2020-03")
        prediction = np.array([[1.25, 2, 3], [-4, -5, -6]])
        test = pd.DataFrame(
            [(3, "pc", "2020-06"), (19, "kg", "2020-05"), (3, "pc", "2020-04"),
             (19, "kg", "2020-06"), (19, "kg", "2020-04"), (3, "pc", "2020-05")],
            columns=["sku", "unit", "month"],
        )
        test["id"] = test["sku"].astype(str) + "_" + test["month"]
        submission = make_submission(history, test, prediction)
        self.assertEqual(list(submission.columns), ["id", "prediction"])
        self.assertEqual(submission["id"].tolist(), test["id"].tolist())
        np.testing.assert_array_equal(submission["prediction"], [-6, 2, -4, 3, 1.25, -5])

        with self.assertRaisesRegex(ValueError, "every SKU and every month"):
            make_submission(history, test.iloc[:-1], prediction)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            make_submission(history, test.iloc[[0, 0, 2, 3, 4, 5]], prediction)
        with self.assertRaisesRegex(ValueError, "must match their SKU and month"):
            make_submission(history, test.assign(id=test["id"].str.cat(["x"] * len(test))), prediction)
        with self.assertRaisesRegex(ValueError, "units must match"):
            make_submission(history, test.assign(unit="pc"), prediction)


if __name__ == "__main__":
    unittest.main()
