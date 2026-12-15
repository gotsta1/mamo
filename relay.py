"""Согласование прогнозов крупных товаров и долей спроса внутри групп."""

import numpy as np

import crest
import exposure
import groups
import panel
import profiles


TIMING = ("beam", "bridge", "orbit")
PROFILE = (*TIMING, "cadence")
VARIANTS = ("relay", "basket", "anchor", "grove", *PROFILE)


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
    return "crest" if variant == "basket" or variant in PROFILE else "rise"


def refine(data, base, *, variant):
    """Построить прогноз с переносом по общему индексу или по стабильным рядам."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown group model: {variant}")
    stable = initial_model(variant) == "crest"
    seasonal = variant == "grove" or variant in PROFILE
    sales, dates = data.sales, data.dates
    reconciled = reconcile(sales, base, partial=stable)
    sized = by_size(sales, reconciled, seasonal=seasonal)
    grouped = groups.adjust(sales, sized)
    index, projected = panel._index(sales, grouped)
    result = profiles.persistence(sales, grouped, index, projected)

    if variant in TIMING:
        result = groups.timing(sales, result)
    if variant not in ("relay", "basket"):
        result = groups.quarter(sales, result)
    if variant == "cadence":
        result = groups.cadence(sales, result)
    if variant in ("bridge", "orbit", "cadence"):
        start = dates[0] - sales.shape[1]
        factor = exposure.multiplier(sales, result, start)
        result *= np.sqrt(factor) if variant == "bridge" else factor
    return result
