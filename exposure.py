"""Поправка по длине месяца, числу будней и производственному календарю."""

import numpy as np
import pandas as pd

import panel


# Обычная норма рабочих дней на пятидневке. В 2020 году без разовых остановок.
# https://www.consultant.ru/document/cons_doc_LAW_303125/e68103c9c6538607e91752520376c2fe8f5da841/
# https://www.consultant.ru/document/cons_doc_LAW_324358/bd0400754033adc7d3539c8654387a8b4e4e8511/
# https://www.consultant.ru/document/cons_doc_LAW_361717/c92855c5700b968e72a8d53ffd07841b39dc120d/
# https://www.consultant.ru/document/cons_doc_LAW_386234/fb7f1e3ec28fee0331b7b5dee4f7ee434c4bf15d/
_WORK = (
    17, 20, 20, 22, 18, 19, 23, 22, 21, 23, 20, 22,
    17, 19, 21, 22, 17, 21, 23, 21, 22, 22, 20, 23,
    15, 19, 22, 22, 19, 21, 22, 22, 22, 21, 20, 22,
    16, 19,
)


def exposure(n, start):
    """Равные веса у числа дней, будней и рабочих дней по производственному календарю."""
    dates = pd.period_range(start, periods=n + 3, freq="M")
    days = dates.days_in_month.to_numpy()
    weekdays = np.array([np.busday_count(f'{d}-01', f'{d + 1}-01') for d in dates])
    # Вне периода конкурса для неизвестных месяцев используем обычную пятидневку.
    known = pd.period_range("2019-01", periods=len(_WORK), freq="M")
    days_by_month = dict(zip(known, _WORK))
    work = np.array([days_by_month.get(d, w) for d, w in zip(dates, weekdays)])
    return (days / 30.4 + weekdays / 21.75 + work / 20.6) / 3


def _cycle(values):
    """Типичный годовой темп, профиль двенадцати месяцев и масштаб шума."""
    t = np.arange(len(values))
    z = np.log(np.maximum(values, .01))
    rates = z[12:] - z[:-12]
    annual = np.median(rates)
    centered = z - annual * t / 12
    profile = np.array([np.median(centered[k::12]) for k in range(12)])
    noise = np.median(abs(rates - annual)) / np.sqrt(2)
    return profile, annual, noise


def multiplier(sales, pred, start):
    """Один множитель на каждый месяц, одинаковый для всех товаров."""
    n = sales.shape[1]
    t = np.arange(n)
    clock = exposure(n, start)
    index, projected = panel._index(sales, pred)
    season, annual, _ = _cycle(index / clock[:n])
    regular = np.exp(season[t % 12] + annual * t / 12)
    target = panel.seasonal_curve(regular, annual) * clock[n:]

    # Половина расхождения в логарифмах. Нормируем, чтобы этот шаг менял только доли.
    volume = pred.sum(axis=0)
    if volume.sum() <= 0:
        return np.ones(3)
    share = np.sqrt(target / projected)
    share /= np.average(share, weights=volume)

    # Поправка к сумме за квартал больше при быстром переходе в новый сезон.
    baseline, _, noise = _cycle(sales.sum(axis=0))
    speed = abs(np.roll(baseline, -2) - np.roll(baseline, 2)) / 4
    pace = np.average(speed[(n + np.arange(3)) % 12], weights=volume)
    return share * np.exp(.25 * (pace - noise))
