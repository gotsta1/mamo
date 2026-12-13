"""Индивидуальная реакция товара на сезонность всего ассортимента."""

import numpy as np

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


def forecast(history):
    """Сезонная модель, дополненная регрессией и прогнозом по похожим товарам."""
    sales = panel.sales_matrix(history)
    index = panel._index(sales)
    future = panel._calendar(index, trend=0.35, recent=0.10)
    personal = _personal(sales, index)
    pooled = panel.relative_forecast(sales)
    return (0.6 * personal + 0.25 * pooled) * future + 0.15 * neighbors.forecast(history)
