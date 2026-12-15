"""Согласование динамики крупных товаров и формы зимней волны спроса."""

import numpy as np

import panel


def _timing_features(sales, index):
    """Положение осенней волны, изменение последнего месяца и шум каждого товара."""
    scale = sales[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    relative = np.log(sales / scale + .12) - np.log(index)
    noise = np.median(np.abs(np.diff(relative, axis=1)), axis=1)
    current = sales[:, -6:]
    previous = sales[:, -18:-12]

    def quarter(block):
        return block[:, -3:].sum(1) / block.sum(1).clip(min=.1)

    # Удвоенная разница долей — изменение среднего за квартал в единицах полугодового среднего.
    portion = 2 * (quarter(current) - quarter(previous))
    changes = np.log((current + .1 * scale) / (previous + .1 * scale))
    latest = changes[:, -1] - changes.mean(axis=1)
    return noise, portion, latest


def timing_rate(sales, index):
    """Рассчитать сдвиг по наиболее стабильной пятой части непрерывно продаваемых товаров."""
    noise, portion, latest = _timing_features(sales, index)
    active = (sales[:, -18:] > 0).all(axis=1)
    if not active.any():
        return np.zeros((len(sales), 1))
    stable = active & (noise <= np.quantile(noise[active], .2))
    changes = .50 * (portion + latest)
    typical = np.median(changes[stable])
    # При равенстве голосов оставляем один типичный сдвиг. При единогласии учитываем два.
    agreement = abs(np.mean(np.sign(changes[stable])))
    rate = typical * (1 + agreement)

    # Если форма самого товара резко изменилась, часть эффекта уже в индивидуальных признаках.
    regularity = 1 / (1 + (noise / .24) ** 2)
    unusual = regularity * np.clip(3 * abs(changes), 0, 1)
    return rate * (1 - np.clip(unusual - np.median(unusual), -.60, .60))[:, None]


def _relative(sales, pred):
    """Отделить движение всего рынка и чувствительность товара к общему сезону."""
    n = sales.shape[1]
    index, projected = panel._index(sales, pred)
    market = np.r_[index, projected]
    relative = np.column_stack((sales, pred)) / market
    scale = relative[:, n-12:n].mean(1, keepdims=True).clip(min=.1)
    values = np.log(relative / scale + .12)
    drift = .60 * np.median(np.log(index[12:] / index[:-12]))
    swing = np.log(market) - drift * (np.arange(n + 3) - n + 1) / 12
    swing -= swing[:n].mean()
    design = np.column_stack([np.ones(n), np.linspace(-1, 1, n), swing[:n]])
    gram = design.T @ design + np.diag([0., 0., .12])
    sensitivity = np.linalg.solve(gram, design.T @ values[:, :n].T)[2]
    return values, values - sensitivity[:, None] * swing


def _directions(values):
    """Изменения за месяц с ограничением вклада единичных выбросов."""
    moves = np.diff(values[:, :-3], axis=1)
    limit = 2.8 * np.median(abs(moves), axis=1, keepdims=True).clip(.1, .6)
    moves = moves.clip(-limit, limit)
    moves -= moves.mean(axis=1, keepdims=True)
    return moves / np.linalg.norm(moves, axis=1, keepdims=True).clip(min=.02)


def _mean(values, score):
    """Средняя траектория наиболее близких рядов по заданной мере сходства."""
    k = min(48, len(values) - 1)
    # При ничьей за последнее место делим его вес поровну между всеми
    # равными соседями. Округление убирает машинный шум только при сравнении.
    rank = score.round(12)
    edge = np.partition(rank, -k, axis=1)[:, -k, None]
    closer = rank > edge
    equal = rank == edge
    fraction = (k - closer.sum(1, keepdims=True)) / equal.sum(1, keepdims=True)
    weights = np.exp((score - score.max(1, keepdims=True)) / .20)
    weights *= closer + equal * fraction
    weights /= weights.sum(1, keepdims=True)
    return weights @ values


def _level_gaps(x):
    """Сдвиг прогнозируемого уровня относительно текущего и годового профилей."""
    known, future = x[:, :-3], x[:, -3:]
    quarter = known[:, -3:].mean(1, keepdims=True)
    level = (.30 * known[:, -1:] + .40 * quarter
             + .30 * np.median(known[:, -6:], axis=1, keepdims=True))
    annual = (.20 * known[:, -13:-10] + .56 * known[:, -12:-9] + .24 * known[:, -11:-8])
    cycle = annual - known[:, -14:-6].mean(1, keepdims=True)
    return future - level - .50 * cycle, future - quarter - .25 * cycle


def proposed_levels(y, base):
    """Оценить изменение уровня по товарам со сходной и противоположной динамикой."""
    out = base.copy()
    size = np.log1p(y[:, -12:].mean(axis=1))
    major = np.flatnonzero(size > 5.8)
    if len(y) <= 1 or not len(major):
        return out
    values, adjusted = _relative(y, base)
    directions = _directions(values)
    own, projected = _level_gaps(adjusted)
    activity = (y[:, -12:] > 0).mean(axis=1)
    stable = (size > 4.5) & (activity > .8)
    if not stable.any():
        stable[:] = True
    typical = projected[stable].mean(axis=0)
    for start in range(0, len(major), 128):
        rows = major[start:start + 128]
        corr = directions[rows] @ directions.T
        penalty = .04 * abs(size[rows, None] - size).clip(max=6.)
        penalty += .35 * abs(activity[rows, None] - activity)
        penalty += 1.5 * (activity < .5)
        penalty[np.arange(len(rows)), rows] = np.inf
        # Разделение на противоположную и синхронную динамику описывает
        # совместные изменения, причинную связь между товарами оно не доказывает.
        opposite = _mean(projected, -corr - penalty)
        together = _mean(projected, corr - penalty)
        shift = .35 * own[rows] + .75 * opposite + .40 * together - .575 * typical
        noise = np.median(abs(np.diff(adjusted[rows, :-3], axis=1)), axis=1)
        trust = (.15 / noise.clip(min=.05)).clip(.35, 1.30)
        weight = ((size[rows] - 5.8) / 3.2).clip(0, 1) * trust
        out[rows] *= np.exp(weight[:, None] * .15 * np.tanh(shift / .15))

    return out


def related_products(y, base):
    """Поправить уровни крупных SKU, сохранив общий прогноз каждого месяца."""
    out = proposed_levels(y, base)
    # Полностью учесть поправку при уровне продаж от 25 средних по ассортименту.
    volume = y[:, -12:].mean(axis=1)
    weight = (np.sqrt(volume / (volume.mean() + 1)) / 5).clip(0, 1)
    out = base + weight[:, None] * (out - base)
    totals = out.sum(axis=0)
    ratio = np.divide(base.sum(axis=0), totals, out=np.ones(3), where=totals > 0)
    return out * ratio


def recovery(sales, pred, months):
    """Оценить долю февраля внутри пары январь–февраль по доступным полным парам."""
    result = pred.copy()
    for j in (0, 1):
        if months[j] != 1:
            continue
        past = np.arange(sales.shape[1] + j - 12, -1, -12)
        january = sales[:, past].sum(axis=0)
        february = sales[:, past + 1].sum(axis=0)
        shares = february / (january + february).clip(min=.1)
        weights = .72 ** np.arange(len(past))
        target = np.dot(weights / weights.sum(), shares)
        first, second = pred[:, j], pred[:, j + 1]
        mass = first + second
        delta = .60 * (target - second.sum() / max(.01, mass.sum()))
        shift = np.clip(delta * mass, -.12 * second, .12 * first)
        result[:, j] -= shift
        result[:, j + 1] += shift
    return result.clip(min=0)
