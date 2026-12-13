"""Проверка прогнозов на прошлых периодах без доступа к тестовым ответам."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import CUTOFFS, HORIZON, baselines, load_train, metrics, save_csv, split
from forecast import VARIANTS, predict
import neighbors


def backtest(train, cutoffs=CUTOFFS):
    """На каждой дате заново обучить модели и собрать агрегаты без выгрузки строк."""
    rows = []
    for cutoff in cutoffs:
        history, actual = split(train, cutoff)
        forecasts = baselines(history)
        forecasts["neighbors"] = neighbors.forecast(history)
        for variant in VARIANTS:
            forecasts[variant] = predict(history, variant)

        last_year = history.drop(columns=["sku", "unit"]).iloc[:, -12:]
        top = np.argsort(-abs(last_year.to_numpy(float)).sum(axis=1), kind="stable")[:50]
        for name, prediction in forecasts.items():
            row = {"cutoff": cutoff, "model": name, **metrics(history, actual, prediction)}
            errors = abs(actual - prediction)
            for i in range(HORIZON):
                row[f"error_{i + 1}"] = errors[:, i].sum()
                row[f"actual_{i + 1}"] = abs(actual[:, i]).sum()
            row["error_top50"] = errors[top].sum()
            row["actual_top50"] = abs(actual[top]).sum()
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows):
    """WAPE по объединённым суммам. MASE остаётся отдельно для каждой даты."""
    grouped = rows.groupby("model")
    totals = grouped.sum(numeric_only=True)
    result = pd.DataFrame({
        "wape": totals["abs_error_sum"] / totals["abs_actual_sum"],
        "worst": grouped["wape"].max(),
    })
    for name in ("1", "2", "3", "top50"):
        result[f"wape_{name}"] = totals[f"error_{name}"] / totals[f"actual_{name}"].replace(0, np.nan)
    rest = totals["abs_actual_sum"] - totals["actual_top50"]
    result["wape_rest"] = (totals["abs_error_sum"] - totals["error_top50"]) / rest.replace(0, np.nan)
    return result.sort_values("wape")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics.csv"))
    parser.add_argument("--monthly", action="store_true", help="Проверить все месяцы с историей от 18 месяцев.")
    args = parser.parse_args()
    if args.train.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the training input.")
    train = load_train(args.train)
    months = train.columns.drop(["sku", "unit"])
    cutoffs = months[17:-HORIZON] if args.monthly else CUTOFFS
    rows = backtest(train, cutoffs)
    save_csv(rows, args.output, args.train)
    print(rows[["cutoff", "model", "wape", "median_mase", "share_lt1", "n_mase"]].round(5).to_string(index=False))
    print("\nWAPE по суммам за все окна")
    print(summarize(rows).round(5).to_string(na_rep="н/д"))
    if args.monthly:
        print("\nДополнительные пересекающиеся окна без четырёх основных")
        print(summarize(rows.loc[~rows.cutoff.isin(CUTOFFS)]).round(5).to_string(na_rep="н/д"))


if __name__ == "__main__":
    main()
