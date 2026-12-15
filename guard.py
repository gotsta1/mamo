"""Сезонный прогноз с поправкой на замедление годового роста продаж."""

import numpy as np

import panel
import profiles
import seasonal


def growth(index):
    """Ослабить длинный тренд, если последнее полугодие заметно слабее истории."""
    rates = np.log(index[12:] / index[:-12])
    typical = np.median(rates)
    recent = rates[-6:]
    baseline = 0.35 * typical + 0.10 * np.median(recent)
    # Учитываем только замедление. При разовом ускорении сохраняем прежний тренд.
    gap = max(0.0, typical - recent.mean())
    noise = max(0.02, np.median(np.abs(rates - typical)))
    weight = gap**2 / (gap**2 + noise**2)
    return baseline + weight * (recent.mean() - baseline)


def combine(sales, index, future, direct):
    """Смешать прямой прогноз с оценками семи сезонных профилей."""
    pooled = profiles.forecast(sales, index, future)
    return 0.80 * direct + 0.20 * pooled


def forecast(history):
    """По одному и тому же будущему индексу построить два прогноза для каждого SKU."""
    sales = panel.sales_matrix(history)
    index = panel._index(sales)
    future = panel.seasonal_curve(index, growth(index))
    direct = seasonal.adaptive(history, sales, index, future)
    return combine(sales, index, future, direct)
