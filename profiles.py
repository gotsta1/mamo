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


def forecast(sales, index, future):
    """Вернуть три месяца в масштабе исходных продаж. На вход подаются только известные продажи."""
    n = sales.shape[1]
    units = sales / index
    scale = units[:, -12:].mean(1, keepdims=True).clip(min=.1)
    # Корень уменьшает влияние всплесков. Сохраняем нулевые значения.
    z = np.sqrt(units / scale + .12)
    covariance = _annual_patterns(index, future)
    # Правдоподобие разностей интегрирует неизвестную дисперсию товара.
    step = np.diff(np.eye(n), axis=0)
    train = covariance[:, :n, :n]
    gram = step @ train @ step.T
    precision = np.linalg.inv(gram)
    changes = np.diff(z, axis=1)
    error = np.einsum("ni,kij,nj->nk", changes, precision, changes, optimize=True)
    evidence = -.5 * np.linalg.slogdet(gram)[1] - .5 * (n - 1) * np.log(error.clip(min=.01))
    likelihood = np.exp(evidence - evidence.max(axis=1, keepdims=True))
    # Четыре уточнения долей профилей во всей выборке и финальный расчёт весов SKU.
    prior = np.full(len(gram), 1 / len(gram))
    for step_number in range(5):
        prob = likelihood * prior
        prob /= prob.sum(axis=1, keepdims=True)
        if step_number < 4:
            prior = .94 * prob.mean(axis=0) + .06 / len(gram)

    # Условное среднее каждого профиля в преобразованной шкале и обратный переход.
    weights = np.linalg.solve(train, covariance[:, :n, n:])
    expected = np.einsum("ni,kih->nkh", z, weights, optimize=True)
    estimates = (expected.clip(min=0)**2 - .12).clip(min=0)
    result = np.einsum("nk,nkh->nh", prob, estimates) * scale * future
    # У константы нет смены уровня, которую можно оценить по разностям.
    flat = np.ptp(sales, axis=1) == 0
    result[flat] = sales[flat, -1:]
    return result
