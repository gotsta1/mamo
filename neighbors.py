"""Перенос сезонной динамики похожих товаров из прошлых лет."""

import numpy as np

from evaluation import HORIZON, SEASON


def _profile(sales, width):
    block = sales[:, -width:]
    scale = 0.65 * abs(block[:, -3:]).mean(axis=1) + 0.35 * abs(block).mean(axis=1)
    normalized = np.divide(block, scale[:, None], out=np.zeros_like(block), where=scale[:, None] > 0)
    # Сжимаем выбросы и повышаем вес последних месяцев при сравнении профилей.
    weights = np.linspace(0.65, 1.35, width) / np.sqrt(width)
    return scale, np.arcsinh(normalized.clip(-6, 6)) * weights


def _distances(query, donors):
    """Квадраты расстояний. Суммируем помесячно, чтобы не хранить массив SKU × SKU × время."""
    distance = np.zeros((len(query), len(donors)))
    for current, past in zip(query.T, donors.T):
        distance += (current[:, None] - past) ** 2
    return distance


def _nearest(distances, k):
    k = min(k, distances.shape[1])
    indices = np.argpartition(distances, k - 1, axis=1)[:, :k]
    return indices, np.take_along_axis(distances, indices, axis=1)


def _weighted_median(values, weights):
    order = np.argsort(values, axis=1, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=1)
    sorted_weights = np.take_along_axis(np.broadcast_to(weights[:, :, None], values.shape), order, axis=1)
    halfway = weights.sum(axis=1)[:, None, None] / 2
    indices = (sorted_weights.cumsum(axis=1) < halfway).sum(axis=1)
    return np.take_along_axis(sorted_values, indices[:, None, :], axis=1)[:, 0]


def forecast(history, *, k=12, width=18):
    """Найти k аналогов в тех же календарных месяцах и вернуть прогноз SKU × 3."""
    # Один порядок доноров даже при перестановке строк и совпадении расстояний.
    order = np.argsort(history["sku"].astype(str).to_numpy(), kind="stable")
    sales = history.drop(columns=["sku", "unit"]).to_numpy(dtype=float)[order]
    n = sales.shape[1]
    if n < 18 or k <= 0 or width < 3:
        raise ValueError("Нужно от 18 месяцев, k > 0 и ширина профиля от 3 месяцев.")
    distances, forecasts = [], []
    for age, stop in enumerate(range(n - SEASON, 4, -SEASON)):
        # Три месяца после stop уже известны. Для сравнения берём только время до stop.
        length = min(width, stop)
        scale, query = _profile(sales, length)
        base, donors = _profile(sales[:, :stop], length)
        distance = _distances(query, donors)
        level_gap = abs(np.log1p(scale)[:, None] - np.log1p(base))
        distance += (0.035 * np.minimum(level_gap, 6)) ** 2 + 0.025 * age
        np.fill_diagonal(distance, np.inf)
        distance[:, base <= 0] = np.inf
        idx, nearest = _nearest(distance, k)
        distances.append(nearest)

        known = sales[:, stop:stop + HORIZON]
        ratio = np.divide(known, base[:, None], out=np.zeros_like(known), where=base[:, None] > 0)
        forecasts.append(ratio[idx] * scale[:, None, None])

    idx, chosen = _nearest(np.concatenate(distances, axis=1), k)
    values = np.take_along_axis(np.concatenate(forecasts, axis=1), idx[:, :, None], axis=1)
    weights = 1 / (0.06 + chosen)
    result = _weighted_median(values, weights)
    # Без доступных аналогов используем собственный уровень за последние три месяца.
    missing = (weights.sum(axis=1) == 0)
    result[missing] = sales[missing, -3:].mean(axis=1, keepdims=True)
    # Для поиска аналогов сохраняем знак возвратов в истории. Сам прогноз спроса
    # ограничен снизу нулём до смешивания и перехода к логарифмам.
    return result[np.argsort(order)].clip(min=0)
