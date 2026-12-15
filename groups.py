"""Прогноз долей, сезонности и возврата к среднему в группах похожих товаров."""

import numpy as np

import panel


def _validate(sales, pred):
    y = np.asarray(sales, dtype=float).clip(min=0)
    base = np.asarray(pred, dtype=float)
    if y.ndim != 2 or y.shape[1] < 18 or base.shape != (len(y), 3):
        raise ValueError("Нужно от 18 месяцев истории и три прогноза на каждый товар.")
    return y, base


def _profiles(y, index):
    """Форма продаж без общего индекса и линейного тренда, изменения по месяцам."""
    def normalize(x):
        centered = x - x.mean(axis=1, keepdims=True)
        return centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(min=.01)

    relative = y / index
    scale = relative[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    sales = np.log(relative / scale + .10)
    time = np.linspace(-1., 1., y.shape[1])
    flat = sales - np.outer((sales @ time) / (time @ time), time)
    moves = np.diff(sales, axis=1)
    cap = 2.7 * np.median(abs(moves), axis=1, keepdims=True).clip(.09, .50)
    return np.column_stack((normalize(flat), normalize(moves.clip(-cap, cap))))


def _groups(y, index, volume, tie=None):
    """Чем больше похож товар на лидера, тем выше его вес в соответствующей группе."""
    profiles = _profiles(y, index)
    # При совпадающих историях лидерам с разными прогнозами нужен стабильный порядок.
    keys = (y.T, -volume) if tie is None else (tie.T, y.T, -volume)
    order = np.lexsort(np.vstack(keys))
    similarity = (profiles @ profiles[order[:48]].T).round(12)
    for count in (12, 24, 48):
        scores = similarity[:, :count]
        weights = np.exp((scores - scores.max(axis=1, keepdims=True)) / .04)
        weights /= weights.sum(axis=1, keepdims=True)
        yield order[:count], weights


def _trust(volume):
    return np.sqrt(volume / volume.sum() / .005).clip(.05, 1)


def _low(index, future):
    return ((1.05 - future / index[-12:].mean()) / .35).clip(0, 1)


def adjust(sales, pred):
    """Сгладить долю товара в низкий сезон с сохранением объёма каждой группы."""
    y, base = _validate(sales, pred)
    volume = y[:, -12:].mean(axis=1)
    if len(y) <= 1 or volume.sum() == 0:
        return base.copy()
    index, future = panel._index(y, base)
    low = _low(index, future)
    if not low.any():
        return base.copy()

    past = y[:, -6:]
    trust = _trust(volume)[:, None, None]
    initial = base[:, None, :]
    estimates = []
    for _, weights in _groups(y, index, volume):
        total = weights.T @ past
        forecast = weights.T @ base
        # Средняя доля за полгода с тройным весом последнего месяца.
        inverse = np.divide(1., total, out=np.zeros_like(total), where=total > 0)
        share = (past * [1, 1, 1, 1, 1, 3]) @ inverse.T / 8
        raw = share[:, :, None] * forecast
        target = initial + trust * (raw - initial)
        parts = weights[:, :, None] * np.clip(target, .40 * initial, 1.60 * initial)
        mass = parts.sum(axis=0)
        scale = np.divide(forecast, mass, out=np.ones_like(mass), where=mass > 0)
        estimates.append((parts * scale).sum(axis=1))
    return base + .60 * low * (np.mean(estimates, axis=0) - base)


def quarter_signal(sales):
    """Возврат к среднему после квартального отклонения у похожих товаров."""
    y = np.asarray(sales, dtype=float).clip(min=0)
    if y.ndim != 2 or y.shape[1] < 18:
        raise ValueError("Нужно от 18 месяцев истории.")

    # Подбираем похожие товары по данным до начала последнего квартала.
    history = y[:, :-3]
    volume = history[:, -12:].mean(axis=1)
    if len(y) <= 1 or volume.sum() == 0:
        return np.zeros(len(y))
    market = panel._index(history)
    scale = (history / market)[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    relative = np.log(y / panel._index(y) / scale + .10)
    typical = np.median(relative[:, -7:-3], axis=1)
    moves = np.diff(relative[:, :-3], axis=1)
    noise = np.median(abs(moves), axis=1).clip(.07, .35)
    change = np.tanh((relative[:, -3:].mean(axis=1) - typical) / noise)
    estimates = []
    for _, weights in _groups(history, market, volume):
        # Убираем собственный вклад товара из среднего отклонения соседей.
        own = (weights ** 2).sum(axis=1)
        total = weights @ (weights.T @ change) - own * change
        count = weights @ weights.sum(axis=0) - own
        estimates.append(total / count.clip(min=.05))
    return -.20 * _trust(volume) * noise * np.mean(estimates, axis=0)


def quarter(sales, pred):
    """Учесть квартальный сдвиг с сохранением общего объёма каждого месяца."""
    y, base = _validate(sales, pred)
    updated = base * np.exp(quarter_signal(y)[:, None])
    total = updated.sum(axis=0)
    return updated * np.divide(base.sum(axis=0), total, out=np.ones_like(total), where=total > 0)


def _levels(values):
    scale = values[:, -15:-3].mean(axis=1, keepdims=True).clip(min=.1)
    return np.log(values / scale + .1)


def _share_shift(path):
    """Изменение доли лидера относительно последних месяцев и прошлого сезона."""
    known, future = path[:, :-3], path[:, -3:]
    year = (.20 * known[:, -13:-10] + .55 * known[:, -12:-9]
            + .25 * known[:, -11:-8])
    previous = (.40 * known[:, -13:-12]
                + .35 * known[:, -15:-12].mean(axis=1, keepdims=True)
                + .25 * np.median(known[:, -18:-12], axis=1, keepdims=True))
    return future - known[:, -2:].mean(axis=1, keepdims=True) - .40 * (year - previous)


def timing(sales, pred):
    """Учесть форму зимнего профиля лидера группы и изменение его доли."""
    y, base = _validate(sales, pred)
    volume = y[:, -12:].mean(axis=1)
    if len(y) <= 1 or volume.sum() == 0:
        return base.copy()
    index, future = panel._index(y, base)
    low = _low(index, future)
    if not low.any():
        return base.copy()

    units = np.column_stack((y, base)) / np.r_[index, future]
    estimates = []
    for anchors, weights in _groups(y, index, volume, tie=base):
        leader = _levels(units[anchors])
        family = _levels(weights.T @ units)
        path = leader[:, -3:]
        signal = .32 * np.tanh((path - path.mean(axis=1, keepdims=True)) / .32)
        shift = _share_shift(leader - family)
        signal += .16 * np.tanh(shift / .32)
        estimates.append(weights @ signal)
    return base * np.exp(.5 * low * np.mean(estimates, axis=0))


def cadence(sales, pred):
    """Перенести заметные различия месяцев на товары со сходным спросом."""
    y, base = _validate(sales, pred)
    volume = y[:, -12:].mean(axis=1)
    if len(y) <= 1 or volume.sum() == 0:
        return base.copy()
    index, future = panel._index(y, base)
    low = _low(index, future)
    if not low.any():
        return base.copy()

    # Отделить отклонение от последних двух месяцев и форму прогноза
    # от общего снижения индекса рынка.
    scale = (y / index)[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    observed = np.log(y / index / scale + .10)
    projected = np.log(base / future / scale + .10)
    change = projected - observed[:, -2:].mean(axis=1, keepdims=True)
    noise = np.median(abs(np.diff(observed, axis=1)), axis=1, keepdims=True).clip(.07, .35)
    strength = np.minimum(1., abs(change) / (2 * noise))
    contrast = projected - projected.mean(axis=1, keepdims=True)
    signal = .32 * np.tanh(contrast / .32) * strength

    estimates = [weights @ signal[anchors]
                 for anchors, weights in _groups(y, index, volume, tie=base)]
    updated = base * np.exp(.5 * low * np.mean(estimates, axis=0))
    total = updated.sum(axis=0)
    return updated * np.divide(base.sum(axis=0), total, out=np.ones_like(total), where=total > 0)
