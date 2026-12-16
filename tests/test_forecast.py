"""Сквозные проверки на синтетической истории без файлов конкурса."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluation import CUTOFFS, save_csv, split
from forecast import VARIANTS, generate, predict, predict_models
import neighbors
import panel
from validate import backtest, summarize


def training_table():
    rng = np.random.default_rng(42)
    months = pd.period_range("2019-01", periods=35, freq="M").astype(str)
    frame = pd.DataFrame(rng.integers(0, 100, size=(55, len(months))), columns=months)
    frame.insert(0, "unit", "test")
    frame.insert(0, "sku", [f"{i:04d}" for i in range(len(frame))])
    return frame


class ForecastTests(unittest.TestCase):
    def test_cli_files_and_repetition(self):
        frame = training_table()
        future = ["2021-12", "2022-01", "2022-02"]
        test = pd.DataFrame([
            (f"{i}_{month}", i, "test", month)
            for i in frame.sku for month in future
        ], columns=["id", "sku", "unit", "month"]).sample(frac=1, random_state=42)
        with tempfile.TemporaryDirectory() as directory:
            train_path, test_path, result = [Path(directory) / f"{s}.csv" for s in ("train", "test", "result")]
            frame.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    self.assertEqual(generate(train_path, test_path, result, variant), len(test))
                    saved = result.read_bytes()
                    generate(train_path, test_path, result, variant)
                    self.assertEqual(saved, result.read_bytes())
                    output = pd.read_csv(result)
                    self.assertEqual(list(output), ["id", "prediction"])
                    self.assertEqual(output.id.tolist(), test.id.tolist())
                    self.assertTrue(np.isfinite(output.prediction).all())
            generate(train_path, test_path, result)
            default_output = result.read_bytes()
            generate(train_path, test_path, result, "anchor")
            self.assertEqual(default_output, result.read_bytes())
            with self.assertRaises(ValueError):
                generate(train_path, test_path, train_path)
            with self.assertRaises(ValueError):
                generate(train_path, test_path, test_path)


    def test_existing_input_alias_is_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            alias = Path(directory) / "other.csv"
            train.write_text("unchanged")
            alias.hardlink_to(train)
            with self.assertRaises(ValueError):
                save_csv(training_table(), alias, train)
            self.assertEqual(train.read_text(), "unchanged")

    def test_zero_horizon_denominator_is_undefined(self):
        frame = training_table()
        frame["2020-12"] = 0
        summary = summarize(backtest(frame, ["2020-11"]))
        self.assertTrue(summary.wape_1.isna().all())
        self.assertTrue(np.isfinite(summary.wape).all())

    def test_hidden_months_cannot_change_predictions(self):
        frame = training_table()
        history, labels = split(frame, CUTOFFS[0])
        frame.loc[:, "2020-12":] += 1000000
        altered, new_labels = split(frame, CUTOFFS[0])
        self.assertFalse(np.array_equal(labels, new_labels))
        for variant in VARIANTS:
            np.testing.assert_array_equal(predict(history, variant), predict(altered, variant))

    def test_batch_and_separate_predictions_match(self):
        frame = training_table()
        for cutoff in (CUTOFFS[0], CUTOFFS[-1]):
            history, _ = split(frame, cutoff)
            together = predict_models(history, tuple(reversed(VARIANTS)))
            for name in VARIANTS:
                with self.subTest(cutoff=cutoff, model=name):
                    np.testing.assert_array_equal(together[name], predict(history, name))

    def test_shared_fit_once_per_cutoff(self):
        frame = training_table()
        with patch("neighbors.forecast", wraps=neighbors.forecast) as nearby, \
                patch("panel.relative_forecast", wraps=panel.relative_forecast) as regression:
            backtest(frame, CUTOFFS[:2])
        for method in (nearby, regression):
            self.assertEqual(method.call_count, 2)
            lengths = [args.args[0].shape[0] for args in method.call_args_list]
            self.assertEqual(lengths, [len(frame)] * 2)
        ends = [call.args[0].columns[-1] for call in nearby.call_args_list]
        self.assertEqual(ends, list(CUTOFFS[:2]))

    def test_wape_aggregation(self):
        rows = backtest(training_table())
        summary = summarize(rows)
        for name, group in rows.groupby("model"):
            self.assertEqual(len(group), len(CUTOFFS))
            self.assertAlmostEqual(summary.loc[name, "wape"], group.abs_error_sum.sum() / group.abs_actual_sum.sum())
            self.assertAlmostEqual(summary.loc[name, "worst"], group.wape.max())
            self.assertAlmostEqual(summary.loc[name, "wape_3"], group.error_3.sum() / group.actual_3.sum())


if __name__ == "__main__":
    unittest.main()
