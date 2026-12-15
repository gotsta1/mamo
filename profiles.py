"""Сезонная модель со случайным уровнем и разными профилями для каждого товара."""

import numpy as np


def _annual_patterns(index, future):
    # Каждый профиль задаёт три амплитуды относительно шума одного наблюдения.
    # Они отвечают за собственный сезон, реакцию на индекс и плавную годовую волну.
    profiles = np.array([
        [0, 0, .2], [0, 4, .2], [.4, 2, 0], [.8, .5, .5],
        [1.6, 1, 1], [.5, .4, 2], [.1, .2, 4],
    ])
    n = len(index)
    t = np.arange(n + 3)
    lag = t[:, None] - t[None, :]
    distance = abs(lag)
    growth = .5 * np.median(np.log(index[12:] / index[:-12]))
    anomaly = np.log(np.r_[index, future]) - growth * t / 12
    anomaly -= anomaly[:n].mean()

    # Общая часть ковариации содержит уровень, случайное блуждание, краткосрочные
    # отклонения и небольшой линейный тренд.
    line = (t + 1 - len(t)) / 12
    common = 30 + .5**2 * np.minimum.outer(t, t) + .4**2 * .55**distance
    common += .3**2 * np.outer(line, line) + np.eye(len(t))
    # Круговая дистанция ставит декабрь рядом с январём.
    arc = 12 / np.pi * np.sin(np.pi * lag / 12)
    own = np.exp(-.5 * (arc / 2.2)**2) * .95**(distance / 12)
    load = np.outer(anomaly, anomaly)
    harmonic = np.cos(2 * np.pi * lag / 12)
    return common + np.einsum("pk,kij->pij", profiles**2, np.stack([own, load, harmonic]))


def _estimate(z, covariance):
    """Получить правдоподобие и условный прогноз каждого профиля по истории."""
    n = z.shape[1]
    # Правдоподобие разностей интегрирует неизвестную дисперсию товара.
    step = np.diff(np.eye(n), axis=0)
    train = covariance[:, :n, :n]
    gram = step @ train @ step.T
    precision = np.linalg.inv(gram)
    changes = np.diff(z, axis=1)
    error = np.einsum("ni,kij,nj->nk", changes, precision, changes, optimize=True)
    evidence = -.5 * np.linalg.slogdet(gram)[1] - .5 * (n - 1) * np.log(error.clip(min=.01))

    # Условное среднее каждого профиля в преобразованной шкале.
    weights = np.linalg.solve(train, covariance[:, :n, n:])
    expected = np.einsum("ni,kih->nkh", z, weights, optimize=True)
    return evidence, expected


def _posterior(evidence, mixing=.06):
    """Распределить веса между моделями, сохранив часть равномерного распределения."""
    k = evidence.shape[1]
    scores = evidence - evidence.max(axis=1, keepdims=True)
    likelihood = np.exp(scores)
    # Четыре уточнения долей профилей во всей выборке и финальный расчёт весов SKU.
    prior = np.full(k, 1 / k)
    for step_number in range(5):
        prob = likelihood * prior
        prob /= prob.sum(axis=1, keepdims=True)
        if step_number < 4:
            prior = (1 - mixing) * prob.mean(axis=0) + mixing / k
    return prob


def forecast(sales, index, future):
    """Вернуть три месяца в масштабе исходных продаж. На вход подаются только известные продажи."""
    units = sales / index
    scale = units[:, -12:].mean(1, keepdims=True).clip(min=.1)
    # Корень уменьшает влияние всплесков. Сохраняем нулевые значения.
    z = np.sqrt(units / scale + .12)
    covariance = _annual_patterns(index, future)
    evidence, expected = _estimate(z, covariance)
    prob = _posterior(evidence)
    estimates = (expected.clip(min=0)**2 - .12).clip(min=0)
    result = np.einsum("nk,nkh->nh", prob, estimates) * scale * future
    # У константы нет смены уровня, которую можно оценить по разностям.
    flat = np.ptp(sales, axis=1) == 0
    result[flat] = sales[flat, -1:]
    return result


def _movement_patterns(index, future):
    # Сохраняем семь годовых профилей. Для каждого добавляем четыре варианта
    # динамики уровня спроса и ошибок относительно него.
    n = len(index) + 3
    t = np.arange(n)
    distance = abs(t[:, None] - t)
    walk = np.minimum.outer(t, t)
    default = _annual_patterns(index, future)
    base_noise = np.eye(n) + .4**2 * .55**distance
    fixed = default - .50**2 * walk - base_noise[None]

    def moving_average(coeffs):
        v = np.array(coeffs)
        correlations = np.correlate(v, v, mode="full")[len(v) - 1:]
        covariance = np.pad(correlations, (0, n - len(v)))[distance] / (v @ v)
        return .25 * base_noise + .75 * covariance

    return np.stack([
        default,
        fixed + .35**2 * walk + moving_average([1., .55, .30, .15]),
        fixed + .18**2 * walk + moving_average([1., .40]),
        fixed + .40**2 * walk + .70**distance,
        fixed + 1.20**2 * walk + base_noise,
    ])


def persistence(sales, pred, index, projected):
    """Поправка для небольших рядов по длительности отклонений от сезонности."""
    n = sales.shape[1]
    units = sales / index
    scale = units[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    z = np.log(units / scale + .12)
    covariance = _movement_patterns(index, projected)
    steps, seasons = covariance.shape[:2]
    models = covariance.reshape(-1, n + 3, n + 3)
    evidence, expected = _estimate(z, models)
    scores = evidence.reshape(len(z), steps, seasons)

    # Сначала оценим годовой профиль. При каждом из них сравним пять вариантов
    # динамики уровня спроса, от краткого всплеска до стойкого изменения.
    annual = _posterior(scores[:, 0], mixing=.08)
    conditional = _posterior(scores.transpose(0, 2, 1).reshape(-1, steps), mixing=.08)
    movement = conditional.reshape(len(z), seasons, steps).transpose(0, 2, 1)
    positive = (np.exp(expected.clip(-6, 3)) - .12).clip(min=0)
    values = (positive * scale[:, None, :] * projected).reshape(len(z), steps, seasons, 3)
    simple = (annual[:, :, None] * values[:, 0]).sum(1)
    full = ((movement * annual[:, None, :])[:, :, :, None] * values).sum((1, 2))

    # Большие ряды уже получили поправку по группам. Ограничим вклад нового шага.
    volume = sales[:, -12:].mean(axis=1, keepdims=True)
    weight = (1 - np.sqrt(volume / (volume.mean() + 1)) / 5).clip(0, 1)
    delta = weight * (full - simple) / (simple + .15 * volume + .1)
    return pred * (1 + (.8 * delta).clip(-.25, .25))
