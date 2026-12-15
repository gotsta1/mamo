"""Прямые прогнозы трёх месяцев по общей сезонности и спросу на каждый SKU."""

import numpy as np
import pandas as pd

HORIZON = 3
YEAR = 12
MIN_HISTORY = 15


def _index(sales, labels=None):
    """Индекс спроса по регулярно продающимся товарам в относительных единицах."""
    stable = (sales > 0).mean(axis=1) >= 0.9
    if not stable.any():
        stable[:] = True
    typical = sales[stable].mean(axis=1, keepdims=True).clip(min=0.01)

    def relative_median(block):
        return np.median(block[stable] / typical, axis=0).clip(min=0.05)

    past = relative_median(sales)
    if labels is None:
        return past
    # Это часть нормировки обучающей цели. Она никогда не попадает в признаки.
    return past, relative_median(labels)


def _calendar(index, trend=0.7, smoothing=1.0, recent=0.0, short=0.0):
    """Оценка годового роста и 12 сглаженных эффектов месяца на лог-шкале."""
    changes = np.log(index[YEAR:] / index[:-YEAR])
    growth = (
        trend * np.median(changes)
        + recent * np.median(changes[-6:])
        + short * np.median(changes[-3:])
    )
    return seasonal_curve(index, growth, smoothing)


def seasonal_curve(index, growth, smoothing=1.0):
    """Сгладить месяцы в логарифмах при заданном годовом темпе роста."""
    n = len(index)
    slope = growth / YEAR
    time = np.arange(n + HORIZON)
    months = np.eye(YEAR)
    design = months[time % YEAR]
    x = design[:n]
    weight = 0.97 ** (n - 1 - time[:n])
    # Штраф за скачок между соседними месяцами, включая декабрь и январь.
    delta = months - np.roll(months, 1, axis=0)
    lhs = (x.T * weight) @ x + smoothing * delta.T @ delta
    rhs = (x.T * weight) @ (np.log(index) - slope * time[:n])
    profile = np.linalg.solve(lhs, rhs)
    return np.exp(design[n:] @ profile + slope * time[n:])


def _features(sales, index, horizon):
    """Признаки одного горизонта, начиная с нулевого (следующий месяц)."""
    relative = sales / index
    scale = relative[:, -YEAR:].mean(axis=1).clip(min=0.1)
    u = relative / scale[:, None]
    last = u[:, -1]
    recent = u[:, -3:].mean(axis=1)
    half_year = u[:, -6:].mean(axis=1)
    level = 0.45 * last + 0.35 * recent + 0.20 * np.median(u[:, -5:], axis=1)

    # Те же месяцы годом ранее и поправка на изменение уровня продаж.
    month = u.shape[1] - YEAR + horizon
    prior = u[:, -16:-12].mean(axis=1)
    annual = u[:, month]
    near3 = u[:, month - 1:month + 2].mean(axis=1)
    near5 = u[:, month - 2:month + 3].mean(axis=1)
    adjustment = np.clip((level + 0.3) / (prior + 0.3), 0.4, 2.2) ** 0.8
    features = np.column_stack([
        last, u[:, -2], u[:, -3], half_year,
        np.median(u[:, -3:], axis=1), np.median(u[:, -6:], axis=1),
        np.ones(len(u)), annual, near3, near5, prior,
        annual * adjustment, near3 * adjustment, near5 * adjustment,
    ])
    return features.clip(0, 5), scale


def _fit(x, y, scale):
    """Итеративно взвешенная регрессия со сглаженной абсолютной ошибкой."""
    weights = np.clip(scale, 0.2, 40 * scale.mean()) ** 0.7
    weights /= weights.sum()
    coef = np.zeros(x.shape[1])
    coef[[0, 7, 3]] = [0.40, 0.35, 0.25]  # старт с простого среднего прогнозов
    penalty = 0.015 * np.eye(x.shape[1])
    for _ in range(10):
        residuals = y - x @ coef
        w = weights / np.sqrt(residuals**2 + 0.08**2)
        xt = x.T * w
        coef = np.linalg.solve(xt @ x + penalty, xt @ y)
    return coef


def relative_forecast(sales):
    """Обучить три регрессии и вернуть прогноз без общего календарного множителя."""
    samples = [[] for _ in range(HORIZON)]
    for stop in range(MIN_HISTORY, sales.shape[1]):
        past = sales[:, :stop]
        labels = sales[:, stop:stop + HORIZON]
        index, label_index = _index(past, labels)
        # Берём только те горизонты, для которых в истории уже известен ответ.
        for h in range(labels.shape[1]):
            x, scale = _features(past, index, h)
            y = labels[:, h] / (scale * label_index[h])
            samples[h].append((x, y, scale))

    index = _index(sales)
    predictions = []
    for h, blocks in enumerate(samples):
        x, y, scale = (np.concatenate(parts) for parts in zip(*blocks))
        coef = _fit(x, y, scale)
        x_new, scale_new = _features(sales, index, h)
        predictions.append((x_new @ coef).clip(min=0) * scale_new)
    return np.column_stack(predictions)


def sales_matrix(history):
    """Проверить длину истории и получить неотрицательные продажи для моделирования."""
    values = history.drop(columns=["sku", "unit"]).to_numpy(dtype=float)
    if values.shape[1] < MIN_HISTORY + HORIZON or not np.isfinite(values).all():
        raise ValueError("Нужно минимум 18 месяцев истории с конечными продажами.")
    # Отрицательные продажи остаются в факте для оценки, в модели берём нижнюю границу 0.
    return values.clip(min=0)


def forecast(history: pd.DataFrame, *, trend=0.7, smoothing=1.0) -> np.ndarray:
    """Обучить по переданной истории и вернуть матрицу SKU × 3 в порядке строк."""
    sales = sales_matrix(history)
    return relative_forecast(sales) * _calendar(_index(sales), trend, smoothing)
