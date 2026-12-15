"""Построение прогноза по двум входным CSV соревнования."""

import argparse
from pathlib import Path

import pandas as pd

from evaluation import load_train, make_submission, save_csv
import early
import guard
import panel
import relay
import seasonal

SEASONAL_VARIANTS = ("adaptive", "smooth", "calendar")
WINTER_VARIANTS = ("rise", "crest", "early")
GROUP_VARIANTS = relay.VARIANTS
VARIANTS = (*WINTER_VARIANTS, *GROUP_VARIANTS, "guard", *SEASONAL_VARIANTS, "blend", "panel")
DEFAULT_MODEL = VARIANTS[0]


def predict_models(history, variants=VARIANTS):
    """Рассчитать несколько моделей с однократным обучением общих компонент."""
    data = seasonal.prepare(history)
    projections = {}
    forecasts = {}
    for variant in variants:
        if variant in GROUP_VARIANTS or variant in WINTER_VARIANTS:
            grouped = variant in GROUP_VARIANTS
            initial = relay.initial_model(variant) if grouped else variant
            if initial not in projections:
                projections[initial] = early.project(data, variant=initial)
            base = projections[initial]
            if grouped:
                result = relay.refine(data, base, variant=variant)
            else:
                result = early.refine(data, base, variant)
        elif variant == "guard":
            result = guard.project(data)
        elif variant in SEASONAL_VARIANTS:
            result = seasonal.project(data, variant=variant)
        elif variant == "neighbors":
            result = data.nearby
        elif variant in ("panel", "blend"):
            result = data.regression * panel._calendar(data.index)
            if variant == "blend":
                result = .70 * result + .30 * data.nearby
        else:
            raise ValueError(f"Unknown variant: {variant}")
        forecasts[variant] = result
    return forecasts


def predict(history, variant=DEFAULT_MODEL):
    """Рассчитать три прогноза на товар, используя только переданную историю."""
    if variant == "panel":
        return panel.forecast(history)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    return predict_models(history, (variant,))[variant]


def generate(train_path, test_path, output_path, variant=DEFAULT_MODEL):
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
    parser.add_argument("--variant", choices=VARIANTS, default=DEFAULT_MODEL)
    args = parser.parse_args()
    size = generate(args.train, args.test, args.output, args.variant)
    print(f"{args.output} · {args.variant} · {size} predictions")


if __name__ == "__main__":
    main()
