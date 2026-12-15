"""Сезонный спад и рост с разной чувствительностью по каждому товару."""

import numpy as np
import pandas as pd

import crest
import guard
import neighbors
import panel
import profiles
import rise
import seasonal


def _curves(index, future):
    """Кривые отклика на общий рынок ниже и выше сезонной нормы."""
    n = len(index)
    t = np.arange(n + 3)
    growth = .6 * np.median(np.log(index[12:] / index[:-12])) / 12
    demand = np.r_[index, future]
    deviation = np.log(demand) - (t - n + 1) * growth
    deviation -= deviation[:n].mean()

    # Отдельно оцениваем плавную форму типичного года.
    design = np.eye(12)[t % 12]
    diff = np.eye(12) - np.roll(np.eye(12), 1, axis=0)
    xt = design[:n].T * .98 ** np.arange(n - 1, -1, -1)
    season = np.linalg.solve(xt @ design[:n] + .8 * diff.T @ diff, xt @ deviation[:n])
    wave = .4 * deviation + .6 * (design @ (season - season.mean()))

    # Шесть симметричных форм и 16 сочетаний разной зимней и летней амплитуды.
    beta = np.array([0., .5, 1., 1.5, 2., 2.8])
    low = np.repeat([.3, 1., 1.6, 2.4], 4)
    high = np.tile([.25, 1., 1.75, 2.5], 4)
    left = np.r_[beta, low][:, None] - 1
    right = np.r_[beta, high][:, None] - 1
    delta = left * np.minimum(wave, 0) + right * np.maximum(wave, 0)
    response = np.exp(np.log(demand) + delta - delta[:, :n].mean(axis=1, keepdims=True))
    response /= response[:, :n].mean(axis=1, keepdims=True)
    prior = np.r_[1., 2., 4., 2., 1., .5, .65 * np.exp(-((low - high) / 1.5) ** 2)]
    return response, prior / prior.sum()


def asymmetric(sales, index, future):
    """Взвесить кривые по отклонениям от сглаженного уровня в доступной истории."""
    n = len(index)
    scale = sales[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    offset = .06
    response, prior = _curves(index, future)
    history = np.log(sales / scale + offset)
    residual = history[:, None, :] - np.log(response[None, :, :n] + offset)

    # После снятия верной сезонности остаётся меньше непредвиденных скачков.
    smooth = residual[:, :, 0]
    loss = np.zeros_like(smooth)
    for t in range(1, n):
        change = residual[:, :, t] - smooth
        loss += np.sqrt(change ** 2 + .12 ** 2)
        smooth = smooth + .42 * change
    score = -2 * (n - 1) * np.log(loss / (n - 1))
    weight = prior * np.exp(score - score.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)

    # Добавляем к недавнему уровню часть отклонения в те же месяцы год назад.
    level = (.45 * residual[:, :, -1:] + .35 * residual[:, :, -3:].mean(2, keepdims=True)
             + .20 * np.median(residual[:, :, -5:], axis=2, keepdims=True))
    previous = residual[:, :, -17:-12].mean(2, keepdims=True)
    annual = (.55 * residual[:, :, -12:-9] + .2 * residual[:, :, -13:-10]
              + .25 * residual[:, :, -11:-8])
    annual += .7 * np.clip(level - previous, -.8, .8)
    level = level + .4 * np.clip(annual - level, -.8, .8)
    pred = np.exp(level) * (response[None, :, n:] + offset) - offset
    return np.einsum("nk,nkh->nh", weight, pred.clip(0, 8)) * scale


def demand_gap(index):
    """Отклонение последних трёх месяцев от годового темпа последнего полугодия."""
    recent = index[-6:]
    previous = index[-18:-12]
    factor = np.exp(np.log(recent / previous).mean())
    return (recent - factor * previous)[-3:].sum()


def winter_index(index, *, adjust=True):
    """В early сразу учесть перенос. В rise он происходит по каждому товару отдельно."""
    trend = np.clip(guard.growth(index), -0.15, 0.18)
    expected = panel.seasonal_curve(index, trend, smoothing=0.5)
    if not adjust:
        return expected

    gap = demand_gap(index)
    # Поправка меняет каждый из трёх прогнозов максимум на 15%.
    weights = 0.25 * np.array([1.0, -0.30, -0.15])
    return expected * (1 - np.clip(gap * weights / expected, -0.15, 0.15))


def project(history, *, variant):
    """Собрать прогноз до согласования товарных долей, используя только историю."""
    if variant not in ("early", "rise", "crest"):
        raise ValueError(f"Unknown winter model: {variant}")
    sales = panel.sales_matrix(history)
    index = panel._index(sales)
    last = history.columns.drop(["sku", "unit"])[-1]
    dates = pd.period_range(pd.Period(last, freq="M") + 1, periods=3, freq="M")
    cold = np.isin(dates.month, [12, 1, 2])

    own = seasonal._personal(sales, index)
    regression = panel.relative_forecast(sales)
    nearby = neighbors.forecast(history)
    result = np.empty((len(history), panel.HORIZON))
    if cold.any():
        future = winter_index(index, adjust=variant == "early")
        reference = panel._calendar(index, trend=0.35, recent=0.10)
        response = asymmetric(sales, index, reference) * future / reference
        relative = 0.60 * own + 0.25 * regression
        direct = relative * future + 0.15 * nearby
        winter = 0.35 * direct + 0.40 * response + 0.25 * profiles.forecast(sales, index, future)
        if variant in ("rise", "crest"):
            # Согласуем сумму на всём горизонте перед выбором зимних столбцов.
            trend = np.clip(guard.growth(index), -0.15, 0.18)
            smooth = panel.seasonal_curve(index, trend)
            baseline = relative * smooth + 0.15 * nearby
            target = guard.combine(sales, index, smooth, baseline).sum()
            if variant == "rise":
                winter = rise.adjust(winter, sales, index, demand_gap(index), future[0], target)
            else:
                rate = crest.timing_rate(sales, index)
                winter = rise.balance(winter, sales, index, rate, target)
        result[:, cold] = winter[:, cold]
    if not cold.all():
        broad = panel._calendar(index, trend=0.35, recent=0.10, smoothing=3.0)
        warm = (0.60 * profiles.forecast(sales, index, broad)
                + (0.10 * own + 0.15 * regression) * broad + 0.15 * nearby)
        result[:, ~cold] = warm[:, ~cold]
    return sales, dates, result


def forecast(history, *, variant="early"):
    """Для зимы учесть сдвиг спроса, для остальных месяцев сильнее сгладить сезон."""
    sales, dates, result = project(history, variant=variant)
    if variant == "crest":
        result = crest.related_products(sales, result)
        result = crest.recovery(sales, result, dates.month)
    return result
