"""Индивидуальная реакция товара на сезонность всего ассортимента."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import neighbors
import panel


def _sensitivity(sales, index):
    """Оценка наклона логарифма спроса SKU по логарифму общего индекса."""
    mean = sales.mean(axis=1, keepdims=True).clip(min=0.1)
    log_sales = np.log(sales / mean + 0.12)
    log_sales -= log_sales.mean(axis=1, keepdims=True)
    time = np.linspace(-1, 1, len(index))
    season = np.log(index)
    season -= season.mean()
    # Вычитаем прямую, чтобы общий рост продаж не приняли за сезонный эффект.
    season -= (season @ time) / (time @ time) * time

    # Штраф тянет наклон к 1. Множитель 1,12 компенсирует сжатие логарифма вблизи среднего.
    beta = (log_sales @ season + 0.25) / (season @ season + 0.25)
    return (beta * 1.12).clip(0, 2.6)


def _personal(sales, index):
    """Оценки по чувствительности и по прошлому году в масштабе без общего индекса."""
    relative = sales / index
    scale = relative[:, -12:].mean(axis=1, keepdims=True).clip(min=0.1)
    z = relative / scale
    last = z[:, -1:]
    recent = z[:, -3:].mean(axis=1, keepdims=True)
    level = 0.45 * last + 0.35 * recent + 0.20 * np.median(z[:, -5:], axis=1, keepdims=True)

    # В z общий эффект уже снят, поэтому добавляем только отличие наклона от единицы.
    beta = _sensitivity(sales, index)[:, None]
    seasonal_ratio = index[-12:-9] / (0.6 * index[-1] + 0.4 * index[-3:].mean())
    cycle = level * seasonal_ratio ** (beta - 1)

    # Усредняем тот же месяц прошлого года с соседними, затем учитываем смену уровня.
    prior = z[:, -15:-12].mean(axis=1, keepdims=True)
    change = np.clip((level + 0.2) / (prior + 0.2), 0.4, 2.2) ** 0.8
    half_year = z[:, -6:].mean(axis=1, keepdims=True)
    prior_half = z[:, -18:-12].mean(axis=1, keepdims=True)
    longer_change = np.clip((half_year + 0.2) / (prior_half + 0.2), 0.35, 2.5) ** 0.75
    annual = 0.55 * z[:, -12:-9] + 0.20 * z[:, -13:-10] + 0.25 * z[:, -11:-8]
    adjusted = annual * (change + longer_change) / 2
    return (0.6 * cycle + 0.4 * adjusted) * scale


def _season_weights(months):
    """С ноября по март больше доверяем собственной сезонности каждого товара."""
    low = np.isin(months, [11, 12, 1, 2, 3])
    personal = np.where(low, 0.75, 0.30)
    nearby = np.where(low, 0.10, 0.25)
    return low, personal, nearby


@dataclass(frozen=True)
class Features:
    """Общие расчёты для одной временной границы. Новому окну нужен свой объект."""
    sales: np.ndarray
    index: np.ndarray
    personal: np.ndarray
    regression: np.ndarray
    nearby: np.ndarray
    dates: pd.PeriodIndex


def prepare(history):
    """Обучить регрессию и найти аналоги один раз на всю группу моделей."""
    sales = panel.sales_matrix(history)
    index = panel._index(sales)
    last = history.columns.drop(["sku", "unit"])[-1]
    dates = pd.period_range(pd.Period(last, freq="M") + 1, periods=3, freq="M")
    return Features(sales, index, _personal(sales, index), panel.relative_forecast(sales),
                    neighbors.forecast(history), dates)


def adaptive(data, future):
    """Базовая смесь с переданным прогнозом общего индекса."""
    return (0.60 * data.personal + 0.25 * data.regression) * future + 0.15 * data.nearby


def project(data, *, variant):
    """Применить одну из трёх схем сезонности к общим компонентам."""
    index = data.index
    if variant == "adaptive":
        future = panel._calendar(index, trend=0.35, recent=0.10)
        return adaptive(data, future)

    personal, pooled, nearby = data.personal, data.regression, data.nearby
    if variant == "smooth":
        future = panel._calendar(index, trend=0.35, recent=0.10, smoothing=3.0)
        return (0.40 * personal + 0.35 * pooled) * future + 0.25 * nearby

    if variant != "calendar":
        raise ValueError(f"Unknown seasonal model: {variant}")
    dates = data.dates
    low, w_personal, w_nearby = _season_weights(dates.month)
    # Слабая регуляризация сохраняет зимние перепады. Летний пик сглаживаем сильнее.
    winter = panel._calendar(index, trend=0.45, recent=0.25, short=0.12, smoothing=0.05)
    summer = panel._calendar(index, trend=0.35, recent=0.10, smoothing=3.0)
    future = np.where(low, winter, summer)
    w_pooled = 1 - w_personal - w_nearby
    return (w_personal * personal + w_pooled * pooled) * future + w_nearby * nearby


def forecast(history, *, variant="adaptive"):
    return project(prepare(history), variant=variant)
