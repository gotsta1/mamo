"""Three-month backtests and baseline forecasts for the competition."""

import argparse
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


HORIZON = 3
SEASON = 12
CUTOFFS = ("2020-11", "2021-02", "2021-05", "2021-08")
BASELINES = ("seasonal", "last", "mean12")
MONTH = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")


def _months(table: pd.DataFrame) -> pd.PeriodIndex:
    keys = ["sku", "unit"]
    if not table.columns.is_unique or not set(keys).issubset(table.columns):
        raise ValueError("Training data must have unique columns including sku and unit.")
    if table.empty or table[keys].isna().any().any() or table[keys].isin([""]).any().any():
        raise ValueError("Training data must have rows and nonempty sku and unit values.")
    if table["sku"].duplicated().any():
        raise ValueError("Training SKUs must be unique.")
    labels = table.columns.drop(keys)
    if labels.empty or any(not isinstance(label, str) or not MONTH.fullmatch(label) for label in labels):
        raise ValueError("Sales columns must be named YYYY-MM.")
    months = pd.PeriodIndex(labels, freq="M")
    if not np.all(np.diff(months.asi8) == 1):
        raise ValueError("Sales months must be consecutive and in chronological order.")
    return months


def _finite_array(values: pd.DataFrame | np.ndarray, name: str) -> np.ndarray:
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain finite numbers.") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite numbers.")
    return values


def _forecast_array(values: np.ndarray, n_sku: int, name: str) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.shape != (n_sku, HORIZON):
        raise ValueError(f"{name} must be an ndarray of shape ({n_sku}, {HORIZON}).")
    return _finite_array(values, name)


def load_train(path: Path | str) -> pd.DataFrame:
    """Read and validate the competition's wide training CSV in file order."""
    train = pd.read_csv(path, dtype={"sku": str, "unit": str}, keep_default_na=False)
    months = _months(train).astype(str)
    _finite_array(train.loc[:, months], "Sales")
    return train


def split(train: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Keep history through cutoff and return the next three months as actuals."""
    months = list(_months(train).astype(str))
    if cutoff not in months:
        raise ValueError(f"Cutoff {cutoff} is missing from the training months.")
    history_end = months.index(cutoff) + 1
    if history_end < SEASON + 1 or len(months) - history_end < HORIZON:
        raise ValueError(f"Cutoff {cutoff} needs at least 13 history months and 3 future months.")
    history = train.drop(columns=months[history_end:]).copy()
    actual_months = months[history_end:history_end + HORIZON]
    actual = _finite_array(train.loc[:, actual_months], "Actual").copy()
    return history, actual


def metrics(history: pd.DataFrame, actual: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    """Compute global WAPE and MASE summaries, excluding zero scales only from MASE."""
    months = _months(history).astype(str)
    if len(months) <= SEASON:
        raise ValueError("MASE needs at least 13 history months.")
    series = _finite_array(history.loc[:, months], "History")
    actual = _forecast_array(actual, len(history), "Actual")
    prediction = _forecast_array(prediction, len(history), "Prediction")
    abs_actual_sum = float(np.abs(actual).sum())
    if abs_actual_sum == 0:
        raise ValueError("WAPE is undefined when all actuals are zero.")

    errors = np.abs(actual - prediction)
    abs_error_sum = float(errors.sum())
    scale = np.abs(series[:, SEASON:] - series[:, :-SEASON]).mean(axis=1)
    eligible = scale > 0
    mase = errors[eligible].mean(axis=1) / scale[eligible]
    return {
        "wape": abs_error_sum / abs_actual_sum,
        "median_mase": float(np.median(mase)) if mase.size else float("nan"),
        "share_lt1": float((mase < 1).mean()) if mase.size else float("nan"),
        "n_mase": mase.size,
        "abs_error_sum": abs_error_sum,
        "abs_actual_sum": abs_actual_sum,
    }


def baselines(history: pd.DataFrame) -> dict[str, np.ndarray]:
    """Forecast the next three months with three rules based on the given history."""
    months = _months(history).astype(str)
    if len(months) < SEASON:
        raise ValueError("Baselines need at least 12 history months.")
    values = _finite_array(history.loc[:, months], "History")
    return {
        "seasonal": values[:, -SEASON:-SEASON + HORIZON].copy(),
        "last": np.repeat(values[:, -1:], HORIZON, axis=1),
        "mean12": np.repeat(values[:, -SEASON:].mean(axis=1, keepdims=True), HORIZON, axis=1),
    }


def make_submission(history: pd.DataFrame, test: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    """Match a forecast matrix to a complete test grid and preserve test ID order."""
    months = _months(history)
    prediction = _forecast_array(prediction, len(history), "Prediction")
    if not test.columns.is_unique or set(test.columns) != {"id", "sku", "unit", "month"}:
        raise ValueError("Test data must have exactly the columns id, sku, unit, month.")
    if test.isna().any().any() or test.isin([""]).any().any():
        raise ValueError("Test data cannot contain empty keys or units.")
    if test["id"].duplicated().any() or test.duplicated(["sku", "month"]).any():
        raise ValueError("Test IDs and SKU/month pairs must be unique.")

    future = pd.period_range(months[-1] + 1, periods=HORIZON, freq="M").astype(str)
    rows = pd.Index(history["sku"]).get_indexer(test["sku"])
    columns = future.get_indexer(test["month"])
    if len(test) != prediction.size or (rows < 0).any() or (columns < 0).any():
        raise ValueError("Test must contain every SKU and every month in the forecast horizon.")
    if not np.array_equal(test["unit"].to_numpy(), history["unit"].to_numpy()[rows]):
        raise ValueError("Test units must match the corresponding training units.")
    if not test["id"].eq(test["sku"].astype(str) + "_" + test["month"]).all():
        raise ValueError("Test IDs must match their SKU and month.")
    return pd.DataFrame({"id": test["id"].to_numpy(copy=True), "prediction": prediction[rows, columns]})


def save_csv(frame, output, *inputs, float_format=None):
    """Атомарная запись CSV без перезаписи входов, в том числе через жёсткую ссылку."""
    output = Path(output)
    for source in inputs:
        if source is not None and output.exists() and output.samefile(source):
            raise ValueError(f"Output must be different from input {source}.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        frame.to_csv(temp, index=False, float_format=float_format, lineterminator="\n")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backtest = commands.add_parser("backtest", help="Score all baselines at the four planned cutoffs.")
    forecast = commands.add_parser("forecast", help="Write a baseline forecast in test ID order.")
    for command in (backtest, forecast):
        command.add_argument("--train", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    forecast.add_argument("--test", type=Path, required=True)
    forecast.add_argument("--baseline", choices=BASELINES, default="seasonal")
    args = parser.parse_args()

    train = load_train(args.train)
    if args.command == "backtest":
        rows = []
        for cutoff in CUTOFFS:
            history, actual = split(train, cutoff)
            for name, prediction in baselines(history).items():
                rows.append({"cutoff": cutoff, "baseline": name, **metrics(history, actual, prediction)})
        output = pd.DataFrame(rows)
    else:
        test = pd.read_csv(args.test, dtype=str, keep_default_na=False)
        output = make_submission(train, test, baselines(train)[args.baseline])
    save_csv(output, args.output, args.train, getattr(args, "test", None))


if __name__ == "__main__":
    _main()
