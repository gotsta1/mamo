"""Построение прогноза по двум входным CSV соревнования."""

import argparse
from pathlib import Path

import pandas as pd

from evaluation import load_train, make_submission, save_csv
import neighbors
import panel
import seasonal

VARIANTS = ("calendar", "adaptive", "blend", "panel")


def predict(history, variant="calendar"):
    """Рассчитать три прогноза на товар, используя только переданную историю."""
    if variant == "calendar":
        return seasonal.forecast(history, by_season=True)
    if variant == "adaptive":
        return seasonal.forecast(history)
    if variant == "blend":
        return 0.70 * panel.forecast(history) + 0.30 * neighbors.forecast(history)
    if variant == "panel":
        return panel.forecast(history)
    raise ValueError(f"Unknown variant: {variant}")


def generate(train_path, test_path, output_path, variant="calendar"):
    train = load_train(train_path)
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    result = make_submission(train, test, predict(train, variant))
    precision = "%.6f" if variant == "panel" else "%.4f"
    save_csv(result, output_path, train_path, test_path, float_format=precision)
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--variant", choices=VARIANTS, default="calendar")
    args = parser.parse_args()
    size = generate(args.train, args.test, args.output, args.variant)
    print(f"{args.output} · {args.variant} · {size} predictions")


if __name__ == "__main__":
    main()
