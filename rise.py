"""Поправки к зимнему прогнозу с переносом части спроса между месяцами."""

import numpy as np


def timing(sales):
    """Фаза товара, глубина годового спада и изменение формы полугодия."""
    def relative(block, lower=.1):
        return block / block.mean(axis=1, keepdims=True).clip(min=lower)

    def center(values, bound):
        return np.clip(values - np.median(values), -bound, bound)

    diff = relative(sales[:, -6:]) - relative(sales[:, -18:-12])
    change = .5 * diff[:, -1:] + .5 * np.median(diff[:, -3:], axis=1, keepdims=True)
    year = sales[:, -12:]
    low, high = np.quantile(year, [.15, .85], axis=1, keepdims=True)
    level = .60 * year[:, -1:] + .40 * year[:, -3:].mean(axis=1, keepdims=True)
    position = (level - low) / (high - low).clip(min=.1)
    spread = np.ptp(np.log(relative(year, .01) + .12), axis=1, keepdims=True)
    phase = .06 * center(position, 1) - .03 * center(spread, 1)
    adjustment = phase * np.array([1., .50, .25]) - .15 * center(change, .5)
    return np.clip(adjustment, -.12, .12)


def spike(sales, index):
    """Сравнить последний месяц с четырьмя предыдущими, сняв два вида сезонности."""
    def avg(a):
        return a.mean(axis=1, keepdims=True).clip(min=.1)

    def excess(z):
        jump = z[:, -1:] - np.median(z[:, -5:-1], axis=1, keepdims=True)
        return np.clip(jump - np.median(jump), -.6, .6)

    recent, previous = sales[:, -6:], sales[:, -18:-12]
    scale = np.sqrt(avg(recent) * avg(previous))
    year_change = np.log(recent / scale + .12) - np.log(previous / scale + .12)
    relative = np.log(sales / index / avg(sales[:, -12:]) + .12)
    return np.maximum(0, .5 * (excess(year_change) + excess(relative)))


def redistribute(winter, rate):
    """Перенести часть первого месяца в два следующих или вернуть часть спроса."""
    amount = np.clip(rate, -.25, .25) * winter[:, :1]
    floor = -2 * winter[:, 1:].min(axis=1, keepdims=True)
    return winter + np.maximum(amount, floor) * np.array([-1., .5, .5])


def adjust(winter, sales, index, gap, first_index, target):
    """Уточнить распределение продаж между месяцами и товарами на зимнем горизонте."""
    return balance(winter, sales, index, gap / 3 / first_index, target)


def balance(winter, sales, index, common_rate, target):
    """Учесть индивидуальные всплески и восстановить общий прогноз за три месяца."""
    rate = common_rate + .12 * spike(sales, index)
    shifted = redistribute(winter, rate)
    adjusted = shifted * (1 + timing(sales))
    total = adjusted.sum()
    if total > 0:
        adjusted *= target / total
    return adjusted
