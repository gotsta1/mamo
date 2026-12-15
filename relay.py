"""Согласование прогнозов крупных товаров и долей спроса внутри групп."""

from dataclasses import dataclass

import numpy as np

import crest
import exposure
import groups
import panel
import profiles


@dataclass(frozen=True)
class Recipe:
    """Шаги, которые различают варианты при одинаковых входных данных."""

    base: str
    seasonal: bool = False
    persistence: bool = True
    quarter: bool = True
    timing: str = "none"
    calendar: float = 0.


RECIPES = {
    "relay": Recipe("rise", quarter=False),
    "basket": Recipe("crest", quarter=False),
    "anchor": Recipe("rise"),
    "grove": Recipe("rise", seasonal=True),
    "beam": Recipe("crest", seasonal=True, timing="share"),
    "bridge": Recipe("crest", seasonal=True, timing="share", calendar=.5),
    "orbit": Recipe("crest", seasonal=True, timing="share", calendar=1.),
    "cadence": Recipe("crest", seasonal=True, timing="noise", calendar=1.),
    "still": Recipe("rise", persistence=False),
    "leaf": Recipe("rise", seasonal=True, timing="noise", calendar=1.),
    "board": Recipe("crest", timing="noise", calendar=1.),
}
VARIANTS = tuple(RECIPES)


def reconcile(sales, pred, *, partial=False):
    """Вернуть месячные суммы, распределив изменение по крупным товарам."""
    raw = crest.proposed_levels(sales, pred)
    # От 1% продаж ассортимента за год используем поправку полностью.
    annual = sales[:, -12:].sum(axis=1, keepdims=True)
    weight = (100 * annual / max(1., annual.sum())).clip(0, 1)
    estimate = pred + weight * (raw - pred)
    target = pred.sum(axis=0)
    actual = estimate.sum(axis=0)
    if partial:
        target = np.sqrt(target * actual)
    capacity = weight * estimate
    total = capacity.sum(axis=0)
    delta = np.divide(target - actual, total, out=np.zeros_like(total), where=total > 0)
    return estimate + capacity * delta


def by_size(sales, pred, *, seasonal=False):
    """Различать всплески, изменение доли и возврат к обычному уровню."""
    def mean(x):
        return x.mean(axis=1, keepdims=True)

    def signal(x):
        dev = x - np.median(x, axis=0, keepdims=True)
        scale = np.median(abs(dev), axis=0, keepdims=True).clip(min=.05)
        return np.tanh(.60 * dev / scale)

    _, z = crest._relative(sales, pred)
    known, future = z[:, :-3], z[:, -3:]
    peak = known[:, -1:] - np.median(known[:, -5:-1], axis=1, keepdims=True)
    small = signal(peak.clip(min=0))
    if seasonal:
        # Прошлогодний уровень с небольшим вкладом соседних месяцев.
        annual = (.56 * known[:, -12:-9] + .20 * known[:, -13:-10] + .24 * known[:, -11:-8])
        medium = signal(annual - mean(known[:, -14:-6]))
        large = .75 * signal(mean(known[:, -18:-12]) - annual)
    else:
        medium = signal(future - mean(known[:, -3:]))
        large = .75 * signal(mean(known[:, -12:]) - mean(future))
    volume = mean(sales[:, -12:])
    size = volume / (volume.mean() + 1)
    correction = np.where(size < 3, small, np.where(size > 24, large, medium))
    return pred * (1 + .06 * correction)


def initial_model(variant):
    """У стабильных рядов и у общего индекса разные оценки сдвига спроса."""
    if variant not in RECIPES:
        raise ValueError(f"Unknown group model: {variant}")
    return RECIPES[variant].base


def refine(data, base, *, variant):
    """Применить один набор поправок к общим прогнозам."""
    stable = initial_model(variant) == "crest"
    recipe = RECIPES[variant]
    sales, dates = data.sales, data.dates
    reconciled = reconcile(sales, base, partial=stable)
    sized = by_size(sales, reconciled, seasonal=recipe.seasonal)
    result = groups.adjust(sales, sized)
    if recipe.persistence:
        index, projected = panel._index(sales, result)
        result = profiles.persistence(sales, result, index, projected)

    # Поправка по доле лидера использует исходные месячные объёмы.
    # Поправка по шуму сравнивает уже скорректированный квартал с историей.
    if recipe.timing == "share":
        result = groups.timing(sales, result)
    if recipe.quarter:
        result = groups.quarter(sales, result)
    if recipe.timing == "noise":
        result = groups.cadence(sales, result)
    if recipe.calendar:
        start = dates[0] - sales.shape[1]
        factor = exposure.multiplier(sales, result, start)
        result *= np.sqrt(factor) if recipe.calendar == .5 else factor
    return result
